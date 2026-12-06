from src.data_science.data_loader import load_dataset
from src.data_science.cleaning import (
    inspect_dataset,
    clean_dataset,
    validate_dataset
)
from src.data_science.eda import generate_eda


def main():
    # Load
    df = load_dataset()

    # Validate
    validate_dataset(df)

    # Inspect original data
    print("\nOriginal dataset report:")
    print(inspect_dataset(df))

    # Clean
    cleaned_df = clean_dataset(df)

    # Inspect cleaned data
    print("\nCleaned dataset report:")
    print(inspect_dataset(cleaned_df))

    # Save processed dataset
    cleaned_df.to_csv(
        "data/processed/cleaned_ai4i2020.csv",
        index=False
    )

    # Generate visualisations
    generate_eda(cleaned_df)

    print("\nData Science pipeline completed!")


if __name__ == "__main__":
    main()
