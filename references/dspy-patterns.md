# DSPy Patterns Reference

Comprehensive patterns derived from production DSPy pipelines (github.com/kmad/aie).

## Environment Configuration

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

LM_CONFIG_FAST = {
    "model": os.getenv("FAST_DSPY_MODEL"),
    "api_key": os.getenv("FAST_DSPY_API_KEY"),
    "api_base": os.getenv("FAST_DSPY_ENDPOINT"),
    "api_version": os.getenv("FAST_DSPY_API_VERSION"),
    "max_tokens": int(os.getenv("FAST_DSPY_MAX_TOKENS", 50_000)),
}

lm = dspy.LM(**LM_CONFIG)
lm_fast = dspy.LM(**LM_CONFIG_FAST)
dspy.settings.configure(lm=lm, track_usage=True, cache=False)
```

## Signatures

Signatures define the I/O contract between code and the LLM.

### Class-Based Signature

```python
class DocumentType(dspy.Signature):
    """Classify a document into a type based on first few page images."""
    document_images: list[dspy.Image] = dspy.InputField()
    document_type: Literal["SEC_FILING", "CONTRACT", "INVOICE"] = dspy.OutputField()
```

### Inline Signature

```python
change_tense_signature = dspy.Signature(
    "time_entry: str -> time_entry_corrected: str"
).with_instructions("Fix spelling errors. Convert to present tense.")
```

### Dynamic Literal Constraint

```python
class ClassifyPage(dspy.Signature):
    page_image: dspy.Image = dspy.InputField()
    page_class = dspy.OutputField()

classify_signature = ClassifyPage.with_updated_fields(
    "page_class",
    type_=Literal[tuple(VALID_CLASSES)],
)
```

## Structured Output with Pydantic

```python
from pydantic import BaseModel, Field

class Transaction(BaseModel):
    transaction_type: str = Field(description="Type of transaction (e.g., Sale, Purchase)")
    shares: int = Field(description="Number of shares involved")
    price_per_share: float = Field(description="Price per share in USD")

class DocumentSchema(BaseModel):
    form_type: str = Field(description="The type of form filed.")
    filing_date: str = Field(description="Filing date in YYYY-MM-DD format.")
    total_shares_sold: int
    transactions: list[Transaction]

class DocumentAnalyzerSchema(dspy.Signature):
    """Analyze document content and extract structured data."""
    document: Attachments = dspy.InputField()
    document_schema: DocumentSchema = dspy.OutputField(
        desc="A structured representation of the document content."
    )
```

## Modules

### Simple Module with Post-Processing

```python
class ProcessEntryModule(dspy.Module):
    def __init__(self):
        super().__init__()
        instructions = """
        Step 1: Fix any spelling errors.
        Step 2: Make sure the text is in present tense.
        Step 3: Remove prohibited phrases.
        """
        sig = dspy.Signature(
            "time_entry: str -> time_entry_corrected: str"
        ).with_instructions(instructions)
        self.change_tense = dspy.Predict(sig)

    def forward(self, original_description):
        entry = self.change_tense(time_entry=original_description)
        entry = entry.time_entry_corrected.rstrip(".")
        entry = entry[0].upper() + entry[1:]
        return dspy.Prediction(corrected_description=entry)
```

### ChainOfThought for Structured Extraction

```python
class Form4Processor(dspy.Module):
    def forward(self, doc: Attachments) -> DocumentSchema:
        result_schema = dspy.ChainOfThought(DocumentAnalyzerSchema)(document=doc)
        return result_schema.document_schema
```

### ReAct with Tools

```python
class VisualAnalyzerWithTools(dspy.Module):
    def __init__(self, image_bytes: bytes):
        super().__init__()
        self.image_bytes = image_bytes
        self.img_dspy = dspy.Image(image_bytes)

    def _overlay_grid(self, grid_shape, grid_color) -> dspy.Image:
        """Overlay grid on image for cell identification."""
        result = overlay_grid_on_image_bytes(self.image_bytes, grid_shape=grid_shape)
        return dspy.Image(result)

    def _crop_region(self, grid_shape, cell_numbers) -> dspy.Image:
        """Crop specific grid cells from image."""
        result = crop_region_by_grid_cells(self.img, grid_shape, cell_numbers)
        return dspy.Image(result)

    def forward(self) -> list[int]:
        sig = dspy.Signature("image -> image_with_grid").with_instructions(
            "Overlay a grid on the image, then crop relevant regions."
        )
        reactor = dspy.ReAct(
            sig,
            tools=[self._overlay_grid, self._crop_region],
            max_iters=8,
        )
        return reactor(image=self.img_dspy)
```

## Batch Processing

```python
gister = dspy.ChainOfThought(ProduceGist)
chunk_summaries = gister.batch([
    dspy.Example(toc_path=toc_path, chunk=chunk).with_inputs("toc_path", "chunk")
    for chunk in chunks
])
```

## Async Concurrency

```python
import asyncio
from dspy.utils.asyncify import asyncify

async def process_file(file_path: str):
    summarizer = asyncify(Summarizer(file_path))
    detector = PDFBoundaryDetector(file_path)

    summary, boundaries = await asyncio.gather(
        summarizer(),
        detector.aforward()
    )
    return summary, boundaries
```

## Multi-Model Context Switching

```python
# Use fast/cheap model for classification
with dspy.context(lm=lm_fast):
    doc_type = dspy.Predict(DocumentType)(document_images=images)

# Use capable model for extraction
with dspy.context(lm=lm):
    data = dspy.ChainOfThought(DocumentAnalyzerSchema)(document=doc)

# Use specific model for multimodal
lm_gemini = dspy.LM(
    model="openrouter/google/gemini-2.5-flash",
    api_base="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
with dspy.context(lm=lm_gemini, cache=False):
    result = visual_analyzer()
```

## Recursive Document Summarization

```python
def massively_summarize(toc_path: list[str], chunks: list[str]):
    # Base case
    if len(chunks) < 5 or len(toc_path) >= 3:
        content = dspy.ChainOfThought(WriteSection)(
            toc_path=toc_path, content_chunks=chunks
        ).section_content
        return f"{toc_path[-1]}\n\n{content}"

    # Produce gist per chunk
    gister = dspy.ChainOfThought(ProduceGist)
    summaries = gister.batch([
        dspy.Example(toc_path=toc_path, chunk=c).with_inputs("toc_path", "chunk")
        for c in chunks
    ])

    # Generate section headers
    headers = dspy.ChainOfThought(ProduceHeaders)(
        toc_path=toc_path,
        chunk_summaries=[s.gist for s in summaries]
    ).headers

    # Classify chunks under headers
    classifier = dspy.ChainOfThought(
        f"toc_path: list[str], chunk -> topic: Literal{headers}"
    )
    topics = classifier.batch([
        dspy.Example(toc_path=toc_path, chunk=c).with_inputs("toc_path", "chunk")
        for c in chunks
    ])

    # Recurse per section
    sections = {h: [] for h in headers}
    for topic, chunk in zip(topics, chunks):
        sections[topic.topic].append(chunk)

    return "\n\n".join(
        massively_summarize(toc_path + [t], sc)
        for t, sc in sections.items()
    )
```

## Evaluation and Metrics

```python
from dspy.evaluate import Evaluate

def spelling_metric(example, pred, trace=None):
    assessor = dspy.Predict(SpellingAssessment)
    assessment = assessor(
        original=str(example.original_description),
        corrected=str(pred.corrected_description),
    )
    return 1.0 if assessment.improvement.lower() == "yes" else 0.0

def semantic_similarity_metric(example, pred, trace=None):
    expected = set(str(example.corrected_description).lower().split())
    predicted = set(str(pred.corrected_description).lower().split())
    intersection = len(expected & predicted)
    union = len(expected | predicted)
    return intersection / union if union > 0 else 0.0

evaluator = Evaluate(devset=dev_examples, num_threads=2, display_table=5)
score = evaluator(module, metric=spelling_metric)
```

## RLM (Recursive Language Model) for Large-Scale Analysis

For tasks that span large codebases, many documents, or complex multi-file analysis, use `dspy.RLM` to automatically decompose the problem into subtasks delegated to sub-LMs.

```python
class CodeScanner(dspy.Signature):
    """Analyze a source tree for security vulnerabilities."""
    source_tree: dict = dspy.InputField(desc="Nested dict of file paths to contents")
    report: str = dspy.OutputField(desc="Comprehensive security audit report")

code_scanner = dspy.RLM(
    CodeScanner,
    max_iterations=35,
    sub_lm=lm_fast,
    verbose=True
)
result = code_scanner(source_tree=source_tree)
```

RLM handles decomposition automatically: it breaks the analysis into subtasks, delegates each to the sub_lm, and synthesizes results. Use a cheaper/faster model as `sub_lm` for cost efficiency.

### When to Use RLM vs Standard Modules

| Scenario | Use |
|----------|-----|
| Single document extraction | `ChainOfThought` or `Predict` |
| Multi-document batch (same schema) | `Predict.batch()` or `ChainOfThought.batch()` |
| Large codebase or document analysis | `dspy.RLM` |
| Iterative tool-based reasoning | `dspy.ReAct` |
| Simple classification | `dspy.Predict` with `Literal` type |
