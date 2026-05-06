OPENAI_API_KEY=***REMOVED*** uv run "/home/k4he/CSE234-Group-Project-Repository/Project 1/Project Export/Metrics/run_judge.py" \
    --output "/home/k4he/CSE234-Group-Project-Repository/Project 1/Project Export/rag-result-submission-test.json" \
    --validation "/home/k4he/CSE234-Group-Project-Repository/Project 1/Project Export/validation-set-golden-qa-pairs.json" \
    --base-url https://tritonai-api.ucsd.edu/v1 \
    --model claude-sonnet-4-6 > "/home/k4he/CSE234-Group-Project-Repository/Project 1/Project Export/judge-score-submission-test.txt"