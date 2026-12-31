"""Offline import/signature check for the optional evaluation dependencies."""

from importlib.metadata import version


def main() -> None:
    import mlflow
    from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    from ragas.run_config import RunConfig

    assert callable(evaluate) and callable(mlflow.log_metrics)
    assert callable(SqlAlchemyStore)
    assert callable(LangchainLLMWrapper) and callable(LangchainEmbeddingsWrapper)
    assert EvaluationDataset.from_list([{
        "user_input": "Question", "response": "Answer", "reference": "Reference",
        "retrieved_contexts": ["Context"],
    }])
    assert [metric.name for metric in (
        Faithfulness(), ContextPrecision(), ContextRecall(), AnswerRelevancy()
    )] == ["faithfulness", "context_precision", "context_recall", "answer_relevancy"]
    assert RunConfig(max_workers=1).max_workers == 1
    print(f"Evaluation imports OK: ragas {version('ragas')}, mlflow {version('mlflow')}")


if __name__ == "__main__":
    main()
