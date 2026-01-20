# Invoice Extraction VLM

A comprehensive invoice data extraction system leveraging Vision-Language Models (VLMs) and OCR technology with extensive validation, benchmarking, and edge case testing.

## Table of Contents
- [Introduction](#introduction)
- [What We Built](#what-we-built)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Results & Benchmarks](#results--benchmarks)
- [Known Limitations](#known-limitations)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

---

## Introduction

This project implements an end-to-end invoice processing pipeline that extracts structured data from invoice images using state-of-the-art Vision-Language Models (VLMs) and traditional OCR. The system includes comprehensive validation against ground truth, extensive edge case testing, and detailed performance benchmarking across multiple models.

### Key Features
- **Multi-Model Support**: Llama-3.2-3B, Qwen-2.5-VL-7B, and PaddleOCR
- **Comprehensive Extraction**: Company name, date, total amount, tax, address, and line items
- **Intelligent Categorization**: Automatic expense category classification
- **Robust Validation**: Fuzzy matching against ground truth with hallucination detection
- **Edge Case Testing**: 10 synthetic degradation types (blur, noise, rotation, etc.)
- **Performance Benchmarking**: Research-quality comparison tables and metrics

---

## What We Built

### Phase 1: Core Extraction
- **VLM Extractor**: Uses OpenRouter API to extract invoice data via vision-language models
- **OCR Baseline**: PaddleOCR v3 for text extraction with regex-based field parsing
- **Image Utilities**: Base64 conversion, preprocessing, and validation

### Phase 2: Validation Layer
- **Fuzzy Matching**: Multi-algorithm string comparison (exact, partial, token sort)
- **Hallucination Detection**: Cross-validation between VLM, OCR, and ground truth
- **Confidence Scoring**: Field-level accuracy metrics

### Phase 3: Table Detection & Line Items
- **VLM-Based Extraction**: Structured JSON parsing of line items
- **Math Validation**: Verifies quantity × unit_price ≈ total
- **Total Verification**: Compares sum of line items against invoice total
- **OCR Spatial Fallback**: Bounding box analysis for table detection

### Phase 4: Expense Categorization
- **VLM-First Strategy**: Leverages model's contextual understanding
- **Keyword Validation**: Vendor and item-based category matching
- **8 Categories**: meals, travel, supplies, utilities, entertainment, healthcare, services, other
- **Confidence Levels**: high, medium, low based on source

### Phase 5: Report Generation
- **Multiple Formats**: JSON, CSV, and text summary reports
- **Analytics**: Category breakdowns, vendor analysis, date ranges
- **Batch Processing**: Automated report generation for datasets

### Phase 6: Benchmarking & Edge Cases
- **Model Comparison**: Field-level accuracy, success rates, hallucination metrics
- **Edge Case Testing**: 10 synthetic degradation types (200 test images)
- **Robustness Analysis**: Severity classification and failure pattern identification

---

## How It Works

### Pipeline Architecture

```
Invoice Image
    ↓
┌─────────────────────────────────────┐
│  1. VLM Extraction (Primary)        │
│     - Company, Date, Total, Tax     │
│     - Address, Category             │
│     - Line Items (JSON)             │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  2. OCR Extraction (Validation)     │
│     - Text blocks + bounding boxes  │
│     - Regex-based field parsing     │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  3. Table Detection                 │
│     - Parse VLM JSON items          │
│     - Validate item math            │
│     - Check totals match            │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  4. Categorization                  │
│     - VLM category (if provided)    │
│     - Keyword matching (fallback)   │
│     - Confidence scoring            │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  5. Validation (if ground truth)    │
│     - Fuzzy matching per field      │
│     - Hallucination detection       │
│     - Accuracy calculation          │
└─────────────────────────────────────┘
    ↓
Structured JSON Output
```

### Extraction Methods

#### VLM Extraction
- Uses structured prompts to guide model output
- Requests JSON format with specific fields
- Handles multi-language and complex layouts
- **Advantage**: Contextual understanding, robust to image quality

#### OCR Extraction
- PaddleOCR for text detection and recognition
- Regex patterns for field extraction:
  - **Company**: First line or specific patterns
  - **Date**: `DD/MM/YYYY`, `MM-DD-YYYY`, etc.
  - **Total**: Currency symbols + numbers
  - **Address**: Multi-line text patterns
- **Advantage**: Fast, offline, deterministic

### Validation Strategy
1. **Field-Level Comparison**: VLM vs Ground Truth vs OCR
2. **Fuzzy Matching**: Handles minor variations (typos, formatting)
3. **Hallucination Detection**: Flags if VLM output differs from both GT and OCR
4. **Confidence Scoring**: correct (>80%), partial (50-80%), incorrect (<50%)

---

## Tech Stack

### Core Technologies
- **Python 3.8+**: Primary language
- **PaddleOCR 2.7+**: OCR engine
- **OpenRouter API**: VLM access (Llama, Qwen, etc.)
- **Pillow**: Image processing
- **OpenCV**: Image transformations

### Libraries & Frameworks
- **fuzzywuzzy**: Fuzzy string matching
- **pandas**: Data analysis and CSV generation
- **tqdm**: Progress bars
- **pyyaml**: Configuration management
- **python-dotenv**: Environment variables

### VLM Models Tested
- **Llama-3.2-3B-Instruct**: Meta's vision-language model
- **Qwen-2.5-VL-7B-Instruct**: Alibaba's multimodal model
- **PaddleOCR**: Traditional OCR baseline

---

## Installation

### Prerequisites
- Python 3.8 or higher
- OpenRouter API key (for VLM models)
- 4GB+ RAM
- (Optional) CUDA-capable GPU for faster processing

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/Adiaparmar/Invoice-Extraction-VLM.git
cd Invoice-Extraction-VLM
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment variables**
```bash
cp .env.example .env
```

Edit `.env` and add your OpenRouter API key:
```
OPENROUTER_API_KEY=your_api_key_here
```

5. **Download SROIE dataset** (optional)
Place the SROIE dataset in `data/test/` with the following structure:
```
data/test/
├── img/          # Invoice images
├── entities/     # Ground truth JSON files
└── box/          # OCR bounding boxes
```

---

## Usage

### Basic Extraction

#### Process Single Invoice
```python
from src.extraction.vlm_extractor import VLMExtractor

extractor = VLMExtractor(model="qwen/qwen-2.5-vl-7b-instruct:free")
result = extractor.extract("path/to/invoice.jpg")

print(result['data'])
```

#### OCR-Only Extraction
```bash
python scripts/run_ocr_only.py
```

### Batch Processing

#### Process Entire SROIE Dataset
```bash
python scripts/run_batch_processing.py
```

This will:
- Process all images in `data/test/img/`
- Validate against ground truth in `data/test/entities/`
- Save results to `data/outputs/sroie_batch_results.json`
- Generate reports in `data/outputs/reports/`

#### GPU Batch Processing
```bash
python scripts/run_gpu_batch_processing.py
```

### Edge Case Testing

#### 1. Generate Synthetic Edge Cases
```bash
python scripts/generate_edge_cases.py
```

Creates 200 degraded images (10 types × 20 images):
- Blurry, Low Contrast, Noisy
- Rotated, Watermarked, Dark
- Overexposed, Compressed
- Partial Crop, Skewed

#### 2. Process Edge Cases
```bash
python scripts/run_edge_case_batch.py
```

#### 3. Benchmark Edge Case Performance
```bash
python scripts/run_edge_case_benchmark.py
```

### Model Benchmarking

```bash
python scripts/run_benchmark.py
```

Compares Llama, Qwen, and OCR across:
- Field-level accuracy
- Success rates
- Table extraction quality
- Hallucination rates

---

## Results & Benchmarks

### Model Performance Comparison

| Model | Success Rate | Company Acc | Date Acc | Total Acc | Address Acc | **Avg Field Acc** | Items Extracted | Totals Match | Hallucination Rate |
|-------|--------------|-------------|----------|-----------|-------------|-------------------|-----------------|--------------|-------------------|
| **Qwen-2.5-VL-7B** | **100%** | **96.54%** | **86.17%** | **99.14%** | **100%** | **95.46%** | 1079 | **53.89%** | **0.0** |
| **Llama-3.2-3B** | **100%** | 87.32% | 82.42% | 72.33% | 93.95% | 84.00% | 974 | 40.41% | **0.0** |
| PaddleOCR | **100%** | 75.50% | 82.71% | 42.36% | 27.95% | 57.13% | 0 | 0% | 1.46 |

**Dataset**: 347 SROIE invoices

### Key Findings

#### Winner: Qwen-2.5-VL-7B
- **Best Overall Accuracy**: 95.46% average field accuracy
- **Perfect Address Extraction**: 100% accuracy
- **Best Total Extraction**: 99.14% (critical for accounting)
- **Zero Hallucinations**: No false information generated
- **Superior Table Extraction**: 53.89% totals match rate

#### VLM vs OCR
- **VLMs excel at**: Complex layouts, multi-language, contextual understanding
- **OCR excels at**: High-quality scans, simple layouts, speed
- **VLM advantage**: 38% better average accuracy than OCR

### Edge Case Robustness

| Edge Case | Total | Success | Failed | Success Rate | Field Accuracy |
|-----------|-------|---------|--------|--------------|----------------|
| **Blurry** | 20 | 20 | 0 | **100%** | **100%** |
| **Low Contrast** | 20 | 20 | 0 | **100%** | **100%** |
| **Rotated** | 10 | 10 | 0 | **100%** | **100%** |
| **Watermarked** | 10 | 10 | 0 | **100%** | **100%** |
| **Dark** | 10 | 10 | 0 | **100%** | **100%** |
| **Overexposed** | 10 | 10 | 0 | **100%** | **100%** |
| **Compressed** | 10 | 10 | 0 | **100%** | **100%** |
| **Noisy** | 20 | 12 | 8 | 60% | 100% |
| **Partial Crop** | 10 | 0 | 10 | **0%** | 0% |
| **Skewed** | 10 | 0 | 10 | **0%** | 0% |

**Overall Robustness**: 78.46% success rate across all edge cases

### Strengths
- Exceptional robustness to image quality degradation
- 100% success on blur, contrast, rotation, watermarks, lighting issues
- VLM-based extraction handles most real-world scenarios

### Weaknesses
- **Geometric Distortions**: 0% success on skewed/distorted images
- **Incomplete Scans**: 0% success on partial crops
- **Noisy Images**: 60% success (40% failure rate)

---

## Known Limitations

### 1. OCR Regex Parsing
**Issue**: OCR extraction uses regex patterns to parse fields from raw text.

**Impact**:
- Patterns may not match all invoice formats
- Non-standard layouts may cause extraction failures
- Different date formats, address styles may be missed

**Example**:
```python
# Regex for date extraction
date_pattern = r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
```

If an invoice uses format like "January 15, 2024", the regex won't match.

**Workaround**: VLM extraction handles these cases better due to contextual understanding.

### 2. False Negatives in Validation
**Issue**: If OCR successfully extracts data but our regex patterns fail, the system may report "extraction failed" even though the data is present.

**Example**:
- OCR correctly reads: "Total: $1,234.56"
- Regex expects: `$\d+\.\d{2}`
- If format is "Total: 1234.56 USD", regex fails
- System reports failure despite correct OCR

**Mitigation**: VLM extraction doesn't rely on regex patterns.

### 3. Edge Case Failures
**Issue**: System fails completely on:
- Severely skewed/distorted images (perspective warping)
- Partial crops (missing critical sections)
- Heavy noise (40% failure rate)

**Recommendation**: Implement preprocessing:
- Perspective correction for skewed images
- Completeness check before processing
- Denoising filters for noisy images

### 4. Table Extraction Accuracy
**Issue**: Only 53.89% (Qwen) and 40.41% (Llama) of invoices have matching totals.

**Causes**:
- Rounding differences
- Missing items
- Tax calculation variations
- VLM parsing errors

**Note**: This doesn't mean extraction is wrong, just that calculated total ≠ invoice total.

### 5. Ground Truth Dependency
**Issue**: Validation requires manually annotated ground truth files.

**Impact**: Without ground truth, cannot calculate accuracy metrics.

**Workaround**: Cross-validation between VLM and OCR can provide confidence estimates.

---

## Project Structure

```
Invoice-Extraction-VLM/
├── config/
│   ├── config.yaml              # Pipeline settings
│   └── prompts.py               # VLM prompts
│
├── src/
│   ├── extraction/
│   │   ├── vlm_extractor.py     # VLM-based extraction
│   │   ├── vlm_extractor_gpu.py # GPU-accelerated VLM
│   │   └── ocr_baseline.py      # PaddleOCR extraction
│   │
│   ├── processing/
│   │   ├── batch_processor.py   # Batch processing logic
│   │   ├── table_detector.py    # Line item extraction
│   │   └── categorizer.py       # Expense categorization
│   │
│   ├── validation/
│   │   ├── fuzzy_matcher.py     # String matching utilities
│   │   └── validator.py         # Validation layer
│   │
│   ├── reporting/
│   │   └── report_generator.py  # Report generation
│   │
│   ├── testing/
│   │   ├── edge_case_image_generator.py
│   │   └── edge_case_tester.py
│   │
│   ├── benchmarking/
│   │   ├── model_benchmark.py
│   │   └── edge_case_benchmark.py
│   │
│   └── utils/
│       ├── logger.py
│       ├── config_loader.py
│       └── image_utils.py
│
├── scripts/
│   ├── run_batch_processing.py
│   ├── run_gpu_batch_processing.py
│   ├── run_ocr_only.py
│   ├── generate_edge_cases.py
│   ├── run_edge_case_batch.py
│   ├── run_edge_case_benchmark.py
│   └── run_benchmark.py
│
├── data/
│   ├── test/                    # SROIE dataset (not included)
│   ├── edge_cases/              # Synthetic edge cases
│   └── outputs/                 # Results and reports
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## Contributing

Contributions are welcome! Areas for improvement:

1. **Preprocessing Pipeline**: Add perspective correction, denoising
2. **More VLM Models**: Test GPT-4V, Gemini, Claude
3. **Better Regex Patterns**: Improve OCR field extraction
4. **Multi-Page Support**: Handle PDF invoices
5. **API Endpoint**: Create REST API for production use
6. **Web Interface**: Build Streamlit/Gradio UI

---


## Acknowledgments

- **SROIE Dataset**: Scanned Receipts OCR and Information Extraction
- **OpenRouter**: VLM API access
- **PaddleOCR**: OCR engine
- **Meta & Alibaba**: Llama and Qwen models

---

## Contact

**Author**: Aditya Kumar Singh  
**GitHub**: [@Adiaparmar](https://github.com/Adiaparmar)  
**Repository**: [Invoice-Extraction-VLM](https://github.com/Adiaparmar/Invoice-Extraction-VLM)

---
