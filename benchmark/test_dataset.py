from typing import List, Dict, Tuple
from dataclasses import dataclass

@dataclass
class TestSample:
    id: str
    texts: List[str]
    task_type: str
    complexity: str
    expected_result: str = ""

class TestDataset:
    def __init__(self):
        self.samples: List[TestSample] = []
        self._generate_samples()

    def _generate_samples(self):
        simple_tasks = [
            ("What is Python?", "general"),
            ("Is this a positive review?", "text_classification"),
            ("Classify: happy or sad", "text_classification"),
            ("Extract names from: John works at Google", "information_extraction"),
            ("Translate: Hello to Chinese", "general"),
            ("Is this spam?", "text_classification"),
            ("What is machine learning?", "general"),
            ("Sentiment: I love this product", "text_classification"),
            ("Extract dates: Meeting on 2024-01-15", "information_extraction"),
            ("What is AI?", "general"),
            ("Classify: movie review positive/negative", "text_classification"),
            ("Extract location: Paris is beautiful", "information_extraction"),
            ("What is deep learning?", "general"),
            ("Sentiment: This is terrible", "text_classification"),
            ("Extract organization: Microsoft releases new product", "information_extraction"),
            ("What is NLP?", "general"),
            ("Classify: sports or tech", "text_classification"),
            ("Extract person: Elon Musk tweeted", "information_extraction"),
            ("What is transformer?", "general"),
            ("Sentiment: Amazing experience", "text_classification"),
            ("Extract time: Event at 3 PM", "information_extraction"),
            ("What is chatbot?", "general"),
            ("Classify: politics or entertainment", "text_classification"),
            ("Extract email: Contact us at support@example.com", "information_extraction"),
            ("What is neural network?", "general"),
            ("Sentiment: Worst purchase ever", "text_classification"),
            ("Extract phone: Call 123-456-7890", "information_extraction"),
            ("What is GPU?", "general"),
            ("Classify: food or travel", "text_classification"),
            ("Extract URL: Visit https://example.com", "information_extraction"),
        ]
        
        complex_tasks = [
            ("Explain this code: def fib(n): if n<=1: return n; return fib(n-1)+fib(n-2)", "code_explanation"),
            ("Analyze and improve this algorithm for better performance", "code_explanation"),
            ("Extract all entities: names, dates, locations from this paragraph about a tech conference held in San Francisco on March 15-17, 2024, attended by CEOs from Apple, Google, and Microsoft", "information_extraction"),
            ("Compare and contrast BERT and GPT architectures", "general"),
            ("Explain how transformers work with attention mechanism in detail", "general"),
            ("Debug this function that's causing memory leaks", "code_explanation"),
            ("Extract relationships between entities: John works for Google, Mary works for Apple, they met at a conference", "information_extraction"),
            ("Explain the difference between synchronous and asynchronous programming", "general"),
            ("Optimize this Python code for GPU acceleration", "code_explanation"),
            ("Extract complex information: The company reported $10M revenue in Q3, up 25% from Q2, with operations in 15 countries", "information_extraction"),
            ("Explain quantum computing basics and its potential impact on AI", "general"),
            ("Write and explain a recursive binary search implementation", "code_explanation"),
            ("Extract and summarize key points from this technical research paper abstract about LLMs", "information_extraction"),
            ("Explain the concept of fine-tuning in machine learning", "general"),
            ("Analyze this SQL query performance issues", "code_explanation"),
            ("Extract all financial data: Revenue $5M, expenses $2M, profit $3M, growth rate 15%", "information_extraction"),
            ("Explain reinforcement learning concepts", "general"),
            ("Debug and fix this concurrent programming bug", "code_explanation"),
            ("Extract and categorize information from a multi-page document summary", "information_extraction"),
            ("Explain attention mechanisms in detail", "general"),
        ]

        for i, (text, task_type) in enumerate(simple_tasks):
            self.samples.append(TestSample(
                id=f"simple_{i+1}",
                texts=[text],
                task_type=task_type,
                complexity="simple"
            ))

        for i, (text, task_type) in enumerate(complex_tasks):
            self.samples.append(TestSample(
                id=f"complex_{i+1}",
                texts=[text],
                task_type=task_type,
                complexity="complex"
            ))

    def get_samples(self) -> List[TestSample]:
        return self.samples

    def get_simple_samples(self) -> List[TestSample]:
        return [s for s in self.samples if s.complexity == "simple"]

    def get_complex_samples(self) -> List[TestSample]:
        return [s for s in self.samples if s.complexity == "complex"]

    def get_samples_by_task_type(self, task_type: str) -> List[TestSample]:
        return [s for s in self.samples if s.task_type == task_type]

    def __len__(self):
        return len(self.samples)

test_dataset = TestDataset()