# Multi-VLM Invoice Extraction System

Automated invoice processing pipeline using Vision-Language Models with OCR validation.

## Features

 **Phase 1 Complete: Core Extraction**
- VLM extraction via OpenRouter API (Qwen, Gemma, Nemotron models)
- OCR baseline using PaddleOCR v3
- Support for multiple invoice formats

 **Phase 2 Complete: Validation Layer**
- Fuzzy string matching for field comparison
- Ground truth validation
- Cross-VLM consensus checking
- Hallucination detection
- Confidence scoring

 **Phase 3 Complete: Table Detection & Line Items**
- VLM-based line item extraction
- Item validation (quantity × price = total)
- Total verification against invoice total
- OCR fallback with spatial analysis
- Row/column detection from bounding boxes

 **Phase 4 Complete: Expense Categorization**
- Vendor-based categorization with keyword matching
- Item-based categorization fallback
- 8 expense categories (meals, travel, supplies, utilities, etc.)
- Confidence scoring (high/medium/low)
- Batch processing support
- Category summaries and analytics

 **Phase 5 Complete: Report Generation**
- JSON export with full invoice data
- CSV export for spreadsheet analysis
- Text summary reports with category breakdowns
- Vendor analysis and top spenders
- Date range tracking
- Batch report generation

## Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Configure environment:**
```bash
cp .env.example .env
# Edit .env and add your OPENROUTER_API_KEY
```

3. **Download SROIE dataset (optional):**
- Download from: https://www.kaggle.com/datasets/urbikn/sroie-datasetv2
- Extract to: `data/raw/sroie_dataset/`

## Usage

### Test Extraction
Test both OCR and VLM extraction on a single invoice:
```bash
python scripts/test_extraction.py path/to/invoice.jpg
```

### Test Validation
Validate VLM output against ground truth and OCR:
```bash
python scripts/test_validation.py data/raw/X51005230616.jpg
```

### Test Table Detection
Extract and validate line items from invoices:
```bash
python scripts/test_table_detection.py data/raw/X51005230616.jpg
```

### Test Categorization
Categorize expenses by vendor and items:
```bash
python scripts/test_categorization.py data/raw/X51005230616.jpg
```

### Test Report Generation
Generate expense reports in multiple formats:
```bash
python scripts/test_reports.py
```

### Batch Processing
Process multiple invoices from SROIE dataset:
```bash
python scripts/run_batch_processing.py
```

### Edge Case Analysis
Analyze edge cases and failure patterns:
```bash
python scripts/run_edge_case_analysis.py
```

### Create Ground Truth
Generate a template for manual annotation:
```bash
python scripts/create_ground_truth.py X51005230616
# Edit data/raw/X51005230616.txt with correct values
```

## Project Structure

```
├── config/              # Configuration files
│   ├── config.yaml     # Pipeline settings
│   └── prompts.py      # VLM prompts
├── src/
│   ├── extraction/     # VLM and OCR extractors
│   ├── validation/     # Validation and fuzzy matching
│   └── utils/          # Utilities
├── scripts/            # Test and utility scripts
└── data/               # Dataset and outputs
```

## Next Steps

- [x] Phase 1: Core extraction (VLM + OCR)
- [x] Phase 2: Validation layer
- [x] Phase 3: Table detection & line item extraction
- [x] Phase 4: Expense categorization
- [x] Phase 5: Report generation & visualization
- [ ] Phase 6: Benchmarking & edge case testing

