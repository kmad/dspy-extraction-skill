---
name: dspy-extraction
description: This skill should be used when building Python data extraction, classification, summarization, or analysis pipelines using DSPy. It applies when the user asks to extract structured data from documents, text, images, or codebases, classify or categorize content, summarize large documents, build LLM-powered analysis tools, or use DSPy patterns like Signatures, Modules, ChainOfThought, ReAct, or RLM. Triggers on requests involving DSPy, structured extraction, document processing, or recursive large-scale analysis.
---

# DSPy Extraction

Build data extraction and analysis pipelines using DSPy's declarative programming model. This skill covers Signatures, Modules, ChainOfThought, ReAct, batch processing, async concurrency, multi-model routing, Pydantic structured output, evaluation metrics, and RLM recursive decomposition.

## Decision Tree

To select the right DSPy pattern for a task:

1. **Single item, simple classification or transformation** -> `dspy.Predict` with a Signature
2. **Single item, reasoning needed for extraction** -> `dspy.ChainOfThought` with a Signature
3. **Many items, same schema** -> `.batch()` on Predict or ChainOfThought
4. **Iterative tool use needed** (e.g., image analysis, web scraping) -> `dspy.ReAct`
5. **Large-scale analysis** (full codebase, many files, deep recursive decomposition) -> `dspy.RLM`
6. **Multi-step pipeline** (classify then extract, or chain operations) -> Custom `dspy.Module`

## Project Setup

### Environment Variables

Every DSPy project should use environment-based configuration for model access:

```
DSPY_MODEL=          # Primary model identifier
DSPY_API_KEY=        # API key for primary model
DSPY_ENDPOINT=       # API base URL (optional, for Azure/custom endpoints)
DSPY_API_VERSION=    # API version (optional, for Azure)
DSPY_MAX_TOKENS=     # Max output tokens (default: 50000)
DSPY_TEMPERATURE=    # Temperature (default: 1.0)
DSPY_CACHE=          # Enable caching (default: True)

FAST_DSPY_MODEL=     # Cheaper/faster model for classification and sub-tasks
FAST_DSPY_API_KEY=
FAST_DSPY_ENDPOINT=
FAST_DSPY_API_VERSION=
FAST_DSPY_MAX_TOKENS=
```

### Initialization Boilerplate

```python
import os
import dspy

LM_CONFIG = {
    "model": os.getenv("DSPY_MODEL"),
    "api_key": os.getenv("DSPY_API_KEY"),
    "api_base": os.getenv("DSPY_ENDPOINT"),
    "api_version": os.getenv("DSPY_API_VERSION"),
    "max_tokens": int(os.getenv("DSPY_MAX_TOKENS", 50_000)),
    "temperature": float(os.getenv("DSPY_TEMPERATURE", 1.0)),
    "cache": os.getenv("DSPY_CACHE", "True").lower() == "true",
}

lm = dspy.LM(**LM_CONFIG)
dspy.settings.configure(lm=lm, track_usage=True)
```

To configure a secondary fast/cheap model for classification or RLM sub-tasks, create a second config dict with the `FAST_DSPY_*` env vars and instantiate `lm_fast = dspy.LM(**LM_CONFIG_FAST)`.

## Core Patterns

### Pattern 1: Structured Data Extraction

For extracting typed data from documents or text. Define a Pydantic model for the output schema, then use `ChainOfThought` for reasoning-backed extraction.

```python
from pydantic import BaseModel, Field

class Invoice(BaseModel):
    vendor: str = Field(description="Vendor or company name")
    date: str = Field(description="Invoice date in YYYY-MM-DD format")
    total: float = Field(description="Total amount in USD")
    line_items: list[LineItem]

class ExtractInvoice(dspy.Signature):
    """Extract structured invoice data from document text."""
    document_text: str = dspy.InputField()
    invoice: Invoice = dspy.OutputField()

# Usage
extractor = dspy.ChainOfThought(ExtractInvoice)
result = extractor(document_text=raw_text)
invoice = result.invoice  # Typed Pydantic object
```

### Pattern 2: Classification with Literal Types

For categorizing inputs into a fixed set of classes. Use `Literal` type constraints on OutputFields.

```python
from typing import Literal

class ClassifyDocument(dspy.Signature):
    """Classify a document by type."""
    document_text: str = dspy.InputField()
    category: Literal["INVOICE", "CONTRACT", "RECEIPT", "OTHER"] = dspy.OutputField()

classifier = dspy.Predict(ClassifyDocument)
result = classifier(document_text=text)
```

For dynamic class sets, use `with_updated_fields`:

```python
classify_sig = ClassifyDocument.with_updated_fields(
    "category", type_=Literal[tuple(dynamic_categories)]
)
```

### Pattern 3: Multi-Step Pipeline as a Module

For complex workflows that chain multiple operations. Encapsulate in a `dspy.Module`.

```python
class DocumentPipeline(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classifier = dspy.Predict(ClassifyDocument)
        self.invoice_extractor = dspy.ChainOfThought(ExtractInvoice)
        self.contract_extractor = dspy.ChainOfThought(ExtractContract)

    def forward(self, document_text: str):
        doc_type = self.classifier(document_text=document_text).category

        if doc_type == "INVOICE":
            return self.invoice_extractor(document_text=document_text).invoice
        elif doc_type == "CONTRACT":
            return self.contract_extractor(document_text=document_text).contract
        else:
            return None
```

### Pattern 4: Batch Processing

For processing many items with the same schema. Use `.batch()` for parallel execution.

```python
extractor = dspy.ChainOfThought(ExtractInvoice)
results = extractor.batch([
    dspy.Example(document_text=doc).with_inputs("document_text")
    for doc in documents
])
invoices = [r.invoice for r in results]
```

### Pattern 5: Multi-Model Routing

Use cheaper models for simple tasks, capable models for complex extraction. Switch with `dspy.context`.

```python
# Classify with fast model
with dspy.context(lm=lm_fast):
    doc_type = dspy.Predict(ClassifyDocument)(document_text=text).category

# Extract with capable model
with dspy.context(lm=lm):
    data = dspy.ChainOfThought(ExtractInvoice)(document_text=text).invoice
```

### Pattern 6: Async Concurrency

For processing independent items concurrently. Use `asyncify` to wrap synchronous DSPy modules.

```python
import asyncio
from dspy.utils.asyncify import asyncify

async def process_documents(paths: list[str]):
    tasks = [asyncify(DocumentPipeline())(document_text=load(p)) for p in paths]
    return await asyncio.gather(*tasks)
```

### Pattern 7: ReAct with Tools

For tasks requiring iterative reasoning with tool access (image analysis, web lookup, file inspection).

```python
class Analyzer(dspy.Module):
    def __init__(self, image_bytes: bytes):
        super().__init__()
        self.img = dspy.Image(image_bytes)

    def _crop(self, x: int, y: int, w: int, h: int) -> dspy.Image:
        """Crop a region from the image."""
        return dspy.Image(do_crop(self.img, x, y, w, h))

    def forward(self):
        sig = dspy.Signature(
            "image -> extracted_data: str"
        ).with_instructions("Analyze the image. Crop regions as needed.")
        reactor = dspy.ReAct(sig, tools=[self._crop], max_iters=8)
        return reactor(image=self.img)
```

### Pattern 8: RLM for Large-Scale Recursive Analysis

For tasks spanning large codebases, many documents, or any problem that benefits from recursive decomposition. `dspy.RLM` automatically breaks the problem into subtasks, delegates each to a sub-LM, and synthesizes results.

```python
class CodebaseAuditor(dspy.Signature):
    """Analyze source code for security vulnerabilities."""
    source_tree: dict = dspy.InputField(desc="Nested dict mapping file paths to contents")
    report: str = dspy.OutputField(desc="Comprehensive security audit report")

auditor = dspy.RLM(
    CodebaseAuditor,
    max_iterations=35,
    sub_lm=lm_fast,  # Use cheaper model for subtasks
    verbose=True
)
result = auditor(source_tree=source_tree)
```

To load a codebase into the nested dict format RLM expects:

```python
import os

def load_source_tree(root: str, extensions: set = {".py", ".js", ".ts"}) -> dict:
    tree = {}
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if any(f.endswith(ext) for ext in extensions):
                path = os.path.join(dirpath, f)
                rel = os.path.relpath(path, root)
                tree[rel] = open(path).read()
    return tree
```

### Pattern 9: Evaluation and Metrics

For measuring and optimizing module quality. Define metric functions and use `Evaluate`.

```python
from dspy.evaluate import Evaluate

def accuracy_metric(example, pred, trace=None):
    return 1.0 if pred.category == example.expected_category else 0.0

evaluator = Evaluate(devset=test_examples, num_threads=2, display_table=5)
score = evaluator(classifier_module, metric=accuracy_metric)
```

LLM-as-judge metrics use a DSPy Signature internally:

```python
def quality_metric(example, pred, trace=None):
    assessor = dspy.Predict(QualityAssessment)
    assessment = assessor(original=example.input, output=pred.output)
    return 1.0 if assessment.is_good.lower() == "yes" else 0.0
```

## Multimodal Support

DSPy supports image inputs via `dspy.Image`:

```python
class ExtractFromImage(dspy.Signature):
    """Extract text content from a document image."""
    page_image: dspy.Image = dspy.InputField()
    extracted_text: str = dspy.OutputField()

# From file path
img = dspy.Image(open("page.png", "rb").read())
# Or from bytes
img = dspy.Image(image_bytes)
```

For multimodal models (Gemini, GPT-4o), switch context:

```python
lm_multimodal = dspy.LM(
    model="openrouter/google/gemini-2.5-flash",
    api_base="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
with dspy.context(lm=lm_multimodal):
    result = extractor(page_image=img)
```

## References

For detailed code examples covering all patterns above, read `references/dspy-patterns.md`. Search for specific patterns using grep:

- `grep -n "Signature" references/dspy-patterns.md` - Signature variants
- `grep -n "class.*Module" references/dspy-patterns.md` - Module patterns
- `grep -n "RLM" references/dspy-patterns.md` - RLM recursive decomposition
- `grep -n "batch" references/dspy-patterns.md` - Batch processing
- `grep -n "ReAct" references/dspy-patterns.md` - Tool-augmented reasoning
