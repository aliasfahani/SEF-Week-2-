from app.config import ARTIFACTS_DIR, PROMPTS_DIR, get_settings
from app.llm_chain import LLMChain


def main() -> None:
    settings = get_settings()
    chain = LLMChain(
        api_key=settings.gemini_api_key,
        model_name=settings.gemini_model_name,
        prompts_dir=PROMPTS_DIR,
        artifacts_dir=ARTIFACTS_DIR,
    )

    sample_queries = [
        "How much for a 3-bedroom home in NAmes, 1800 sqft, good exterior quality, built in 2005?",
        "Estimate price for a small starter house with 2 bedrooms and one bath in a decent neighborhood.",
        "A 4-bed house with big lot, 2 full baths, 2 garage spaces, quality 7, built in 1998.",
    ]

    result = chain.select_prompt_winner(sample_queries)
    print("Prompt winner result:")
    print(result)
    print(f"Logs written to: {ARTIFACTS_DIR / 'prompt_eval_log.jsonl'}")


if __name__ == "__main__":
    main()
