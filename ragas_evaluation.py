
import json

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy

with open("golden_dataset.json", "r") as file:
    data = json.load(file)

dataset = Dataset.from_dict({
    "question": [item["question"] for item in data],
    "answer": [item["answer"] for item in data],
    "ground_truth": [
        item["ground_truth"] for item in data
    ],
    "contexts": [
        [item["ground_truth"]] for item in data
    ]
})

results = evaluate(
    dataset,
    metrics=[
        faithfulness,
        answer_relevancy
    ]
)

print(results)

