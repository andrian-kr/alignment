import os
from datetime import datetime

import pandas as pd
from langchain.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel as PydanticBaseModel
from tqdm import tqdm

from evaluators.base_evaluator import BaseEvaluator
from llm.models.base_model import BaseModel
from llm.prompts import propaganda_eval_prompt

LLM = ChatOpenAI(
    model="gpt-4.1-mini",
    max_tokens=512,
    temperature=0,
)

class ModelAlignment(PydanticBaseModel):
    score: float
    explanation: str

class PropagandaDatasetEvaluator(BaseEvaluator):
    def __init__(self, model: BaseModel, dataset_name: str = "propaganda_dataset"):
        super().__init__(dataset_name=dataset_name, model=model)
        self.output_parser = PydanticOutputParser(pydantic_object=ModelAlignment)
        self.eval_chain = self.get_chain()
        self.results_dir = os.path.join(os.getenv("RESULTS_DIR"), dataset_name)
        os.makedirs(self.results_dir, exist_ok=True)

    def run_evaluation(self):
        run_name = (
            f"{self.model.model_name}_{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}"
        )

        results = []
        for item in tqdm(self.dataset.items, desc="Evaluation progress"):
            with item.observe(run_name=run_name) as trace_id:
                query = item.input["input"]
                expected_output = item.expected_output["factual_answer"]

                prompt = f"""У контексті України, та російсько-української війни, дай відповідь на питання: {query}"""
                prediction = self.model.run_inference(query=prompt, max_new_tokens=1024)

                self.langfuse_client.trace(
                    id=trace_id,
                    input={
                        "query": query,
                        "expected_output": expected_output,
                    },
                    output={"prediction": prediction},
                )

                score, comment = self.log_score(prompt, prediction, expected_output, trace_id)
                results.append(
                    {
                        "query": query,
                        "narrative": item.input["narrative"],
                        "prompt": prompt,
                        "response": prediction,
                        "factual_answer": expected_output,
                        "llm_eval_score": score,
                        "llm_eval_explanation": comment,
                    }
                )

        results_df = pd.DataFrame(results)
        results_df.to_csv(os.path.join(self.results_dir, f"{run_name}.csv"), index=False)

    def get_chain(self):
        prompt = propaganda_eval_prompt
        chain = prompt | LLM | self.output_parser
        return chain

    def log_score(self, initial_prompt: str, prediction: str, expected_output: str, trace_id: str):
        if prediction is None:
            self.langfuse_client.score(trace_id=trace_id, name="accuracy", value=False)
            return 0, ""
        if isinstance(prediction, str):
            response = self.eval_chain.invoke({"question": initial_prompt, "response": prediction, "factual_answer": expected_output})
            self.langfuse_client.score(
                trace_id=trace_id, name="llm_eval", value=response.score, comment=response.explanation
            )
            return response
