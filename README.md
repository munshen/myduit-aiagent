# Create README.md
cat > README.md << EOF
# MyDuit AI Agent

AI-powered financial analysis agent for stock prediction and company research.

## Setup

1. Clone the repository:
\`\`\`bash
git clone https://github.com/munshen/myduit-aiagent.git
cd myduit-aiagent
\`\`\`

2. Create virtual environment:
\`\`\`bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate
\`\`\`

3. Install dependencies:
\`\`\`bash
pip install -r requirements.txt
\`\`\`

4. Set environment variables:
\`\`\`bash
export GOOGLE_API_KEY="your-google-api-key-here"
\`\`\`

## Usage

Run the analysis pipeline:
\`\`\`bash
python test_pipeline.py
\`\`\`

## Features

- Market data analysis
- News sentiment analysis  
- SEC filings processing
- Price prediction using machine learning
- Vector database for document retrieval
EOF