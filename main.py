def main():
    print("MindAdapt-XAI Project")
    print("Environment setup successful!")


if __name__ == "__main__":
    main()

    hf download Lucifer454545/MindAdapt-XAI-MentalReddit `
    --repo-type dataset `
    --include "models/downstream/depression_severity/modernbert/dapt_1000000_seed42/**" `
    --local-dir "C:\Users\Shreyas\Desktop\MindAdapt-XAI"