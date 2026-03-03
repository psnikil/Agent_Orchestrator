
from RLM.graph import create_rlm_graph,RLMGraphExecutor


if __name__ == "__main__":
    
    # Initialize executor
    executor = RLMGraphExecutor(
        model_name="gpt-5-mini",
        verbose=True
    )
    
    # Example document
    sample_context = """
    Machine Learning Fundamentals:
    
    Chapter 1: Introduction
    Machine learning is a subset of artificial intelligence that focuses on
    enabling systems to learn from data without being explicitly programmed.
    
    Chapter 2: Supervised Learning
    In supervised learning, the algorithm learns from labeled data.
    Common algorithms include linear regression, logistic regression,
    decision trees, random forests, and support vector machines.
    
    Chapter 3: Unsupervised Learning
    Unsupervised learning deals with unlabeled data. Key techniques include
    clustering (k-means, hierarchical), dimensionality reduction (PCA),
    and anomaly detection.
    
    Chapter 4: Deep Learning
    Deep learning uses neural networks with multiple layers to learn
    hierarchical representations of data.
    
    Chapter 5: Evaluation Metrics
    Important metrics for evaluating ML models include accuracy, precision,
    recall, F1-score, AUC-ROC, and cross-validation.
    """ * 50  # Repeat to simulate larger document
    
    # Execute
    result = executor.execute(
        prompt="What are the main topics and key techniques discussed in this document about machine learning?",
        context=sample_context,
        max_iterations=5
    )
    
    # Print results
    print("\n" + "="*70)
    print("RLM EXECUTION COMPLETE")
    print("="*70)
    print(f"\nAnswer:\n{result['response']}")
    print(f"\nIterations: {result['iterations']}")
    print(f"Success: {result['success']}")
    print(f"Termination Reason: {result['termination_reason']}")
    print(f"\nMetadata:")
    for key, value in result['metadata'].items():
        if key != "logs":
            print(f"  {key}: {value}")
    
    # Print execution logs
    print(f"\nExecution Logs:")
    for log in result['metadata']['logs']:
        print(f"\n  Iteration {log['iteration']}:")
        print(f"    Success: {log['success']}")
        if 'error' in log:
            print(f"    Error: {log['error']}")