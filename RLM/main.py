
from RLM.graph import create_rlm_graph,RLMGraphExecutor
import pymupdf
import os

if __name__ == "__main__":
    

    data_folder_path = "./data/lucio_dataset/"
    file_name = "1649061896992.PDF"
    doc_path = os.path.join(data_folder_path, file_name)
    print(f'the path of the document is {doc_path}')
    # Initialize executor
    executor = RLMGraphExecutor(
        model_name="qwen2.5:14b-instruct",
        verbose=True
    )
    large_document = []
    doc = pymupdf.open(filename=doc_path)
    for page in doc:
        large_document.append("Page Number: "+str(page.number)+"\n"+page.get_text()+"\n\n")
    print(f'the size of the large document is {len(large_document)}')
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
    """ * 15  # Repeat to simulate larger document
    
    # Execute
    result = executor.execute(
        prompt="Can you tell me all the directors in the Nomination Remuneration Committee and information related to the committe?",
        context=large_document,
        max_iterations=10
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