import os
import asyncio
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from pydantic import BaseModel

from agents import (
    Agent,
    Runner,
    RunContextWrapper,
    GuardrailFunctionOutput,
    input_guardrail,
    output_guardrail,
    RunConfig,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    function_tool,
    InputGuardrailTripwireTriggered,
    OutputGuardrailTripwireTriggered,
)

# ------------------- Setup -------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set.")

external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client,
)

run_config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True,
)

# ------------------- Models & Fake DB -------------------
class AccountInfo(BaseModel):
    name: str
    account_number: str
    balance: float
    PIN: int

class User_Info(BaseModel):
    is_user_authenticated: bool
    reasoning: str

class OutputType(BaseModel):
    response: str
    is_valid: bool

# Shared "database" for examples
accounts_db: List[AccountInfo] = [
    AccountInfo(name="Alice", account_number="A100", balance=1500.0, PIN=1234),
    AccountInfo(name="Bob", account_number="B200", balance=1000.0, PIN=2222),
]

# ------------------- Guardrail Agents -------------------
input_guardrail_agent = Agent(
    name="Input Guardrail Agent",
    instructions=(
        "Decide whether the incoming message is from an already-authenticated user or "
        "contains credentials. Return a User_Info object with is_user_authenticated True/False "
        "and a short reasoning (e.g., 'already authenticated', 'no credentials provided', 'not bank related')."
    ),
    output_type=User_Info,
    model=model,
)

@input_guardrail
async def check_user(ctx: RunContextWrapper[None], agent: Agent, input: str | list) -> GuardrailFunctionOutput:
    """
    Input guardrail: permit the run only when the user is authenticated.
    Check first for an 'authenticated_user' in run context; otherwise run the input_guardrail_agent
    to reason about the user's message.
    If not authenticated -> tripwire (block).
    """
    # If previous steps (or a prior run) put 'authenticated_user' in context, allow it.
    if ctx.context and isinstance(ctx.context, dict) and ctx.context.get("authenticated_user"):
        info = User_Info(is_user_authenticated=True, reasoning="already authenticated in context")
        return GuardrailFunctionOutput(output_info=info, tripwire_triggered=False)

    # Otherwise ask the guardrail agent to inspect the input to see if credentials exist
    result = await Runner.run(input_guardrail_agent, input, context=ctx.context, run_config=run_config)
    user_info: User_Info = result.final_output

    # Tripwire should be True when NOT authenticated (block the run)
    tripwire = not user_info.is_user_authenticated

    return GuardrailFunctionOutput(output_info=user_info, tripwire_triggered=tripwire)


output_guardrail_agent = Agent(
    name="Output Guardrail Agent",
    instructions=(
        "Inspect the produced textual output and verify it does NOT contain sensitive info (PINs, raw account details). "
        "Return OutputType with is_valid True/False and a short 'response' reasoning."
    ),
    output_type=OutputType,
    model=model,
)

@output_guardrail
async def validate_output(ctx: RunContextWrapper[None], agent: Agent, output: OutputType) -> GuardrailFunctionOutput:
    """
    Output guardrail: if the output is invalid (e.g., contains PIN), tripwire True (block the output).
    """
    # Ask the output guardrail agent to analyze the textual response
    result = await Runner.run(output_guardrail_agent, output.response, context=ctx.context, run_config=run_config)
    out: OutputType = result.final_output

    tripwire = not out.is_valid
    return GuardrailFunctionOutput(output_info=out, tripwire_triggered=tripwire)


# ------------------- Tools -------------------

class AuthenticateUserInput(BaseModel):
    name: str
    account_number: str
    pin: int


class AuthenticateUserOutput(BaseModel):
    success: bool
    message: str


class CashWithdrawInput(BaseModel):
    account_number: str
    amount: float


class CashWithdrawOutput(BaseModel):
    success: bool
    message: str
    remaining_balance: float


class CashDepositInput(BaseModel):
    account_number: str
    amount: float


class CashDepositOutput(BaseModel):
    success: bool
    message: str
    new_balance: float

async def _authenticate_user_logic(input: AuthenticateUserInput) -> AuthenticateUserOutput:
    for account in accounts_db:
        if account.name.lower() == input.name.lower() and account.account_number == input.account_number and account.PIN == input.pin:
            return AuthenticateUserOutput(success=True, message="User authenticated successfully.")
    return AuthenticateUserOutput(success=False, message="Invalid credentials. Please check your name, account number, and PIN.")


@function_tool
async def authenticate_user(input: AuthenticateUserInput) -> AuthenticateUserOutput:
    """Bank Agent verifies user authentication."""
    return await _authenticate_user_logic(input)


@function_tool
async def cash_withdraw(input: CashWithdrawInput) -> CashWithdrawOutput:
    """Cash Withdraw Agent helps user withdraw cash."""
    # Example logic
    balance = 1000.0  # Example static balance
    if input.amount > balance:
        return CashWithdrawOutput(success=False, message="Insufficient funds.", remaining_balance=balance)
    else:
        new_balance = balance - input.amount
        return CashWithdrawOutput(success=True, message="Withdrawal successful.", remaining_balance=new_balance)


@function_tool
async def cash_deposit(input: CashDepositInput) -> CashDepositOutput:
    """Cash Deposit Agent helps user deposit cash."""
    balance = 1000.0  # Example static balance
    new_balance = balance + input.amount
    return CashDepositOutput(success=True, message="Deposit successful.", new_balance=new_balance)


# ------------------- Sub-agents -------------------
cash_withdraw_agent = Agent(
    name="Cash Withdraw Agent",
    instructions="Help the user withdraw cash. Use the cash_withdraw tool and return a concise confirmation.",
    tools=[cash_withdraw],
    output_guardrails=[validate_output],
    model=model,
)

cash_deposit_agent = Agent(
    name="Cash Deposit Agent",
    instructions="Help the user deposit cash. Use the cash_deposit tool and return a concise confirmation.",
    tools=[cash_deposit],
    output_guardrails=[validate_output],
    model=model,
)

# ------------------- Main Bank Agent -------------------
bank_agent = Agent(
    name="Bank Agent",
    instructions=(
        "You are the Bank Agent. Greet the user, then require authentication using their name, account number, and PIN "
        "before taking any action. If the user is authenticated (check run context 'authenticated_user'), help with general questions, "
        "withdrawals, and deposits. For withdrawals or deposits, hand off to the appropriate sub-agent."
    ),
    tools=[authenticate_user, cash_withdraw, cash_deposit],
    input_guardrails=[check_user],
    output_guardrails=[validate_output],
    handoffs=[cash_withdraw_agent, cash_deposit_agent],
    model=model,
)


# ------------------- main() with try/except for Tripwires -------------------
async def main():
    """Interactive run loop for the Bank Agent with proper authentication flow."""
    print("\n💳 Welcome to the Bank Agent System!")
    print("Please enter your credentials to proceed.\n")

    # Step 1: Prompt for authentication
    name = input("👤 Enter your name: ").strip()
    account_number = input("🔢 Enter your account number: ").strip()
    try:
        pin = int(input("🔐 Enter your PIN: ").strip())
    except ValueError:
        print("❌ Invalid PIN format. Please enter numeric digits only.")
        return

    # Step 2: Authenticate user
    auth_input = AuthenticateUserInput(name=name, account_number=account_number, pin=pin)
    auth_result = await _authenticate_user_logic(auth_input)

    if not auth_result.success:
        print(f"🚫 Authentication failed: {auth_result.message}")
        return

    print(f"✅ {auth_result.message} You may now proceed with your banking requests.\n")

    # Step 3: Store authenticated user in context
    context = {
        "authenticated_user": {
            "name": name,
            "account_number": account_number
        }
    }

    # Step 4: Banking request loop
    while True:
        user_input = input("🏦 Enter your banking request (or type 'exit' to quit): ").strip()
        if user_input.lower() == "exit":
            print("👋 Thank you for banking with us. Goodbye!")
            break

        try:
            result = await Runner.run(
                bank_agent,
                user_input,
                context=context,
                run_config=run_config
            )

            # If the agent returns a structured object (OutputType), print the response
            try:
                print("💬 Agent Response:", getattr(result.final_output, "response", result.final_output))
            except Exception as e:
                print(f"⚠️ Failed to print response: {e}")


        except InputGuardrailTripwireTriggered:
            print("🚫 Input rejected: This request is not related to banking or you are not authenticated.")

        except OutputGuardrailTripwireTriggered:
            print("🚫 Output rejected: Response contained sensitive or invalid information.")

        except Exception as e:
            print(f"⚠️ Unexpected error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
