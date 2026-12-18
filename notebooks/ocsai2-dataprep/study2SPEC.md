# SPEC.md - Cross-Lingual Translation and Clustering Pipeline

## Overview

This document outlines the technical specifications for implementing the cross-lingual translation and clustering pipeline for Study 2 of the Ocsai 2 research. The goal is to create a dataset where semantically identical responses are clustered together regardless of language, enabling a truly cross-lingual scoring model.

## 1. Question Translation

### Purpose
Create a consistent translation of all unique question/prompt pairs to ensure uniformity across languages.

### Implementation
1. **Extract unique question/prompt pairs**
   - Identify all unique combinations of `question` and `prompt` from the dataset
   - Preserve the original language information

2. **Prepare translation template**
   ```json
   [
     {
       "id": "unique_id",
       "original": {"lang": "pol", "question": "Jakie jest zaskakujące zastosowanie dla PUSZKI?", "prompt": "puszka"},
       "translations": [
         {"lang": "eng", "question": null, "prompt": null},
         {"lang": "ara", "question": null, "prompt": null},
         ...
       ]
     }
   ]
   ```

3. **Translate using LLM**
   - Use a high-quality LLM (e.g., Claude 3.7 Sonnet) to complete the translations
   - Ensure all target languages are covered: English, Chinese, German, Italian, Polish, Dutch, French, Russian, Arabic, Hebrew, Spanish

4. **Create lookup dictionary**
   - Store as a DataFrame with keys: `original_lang`, `original_question`, `original_prompt`, `target_lang`, `translated_question`, `translated_prompt`
   - This allows quick access to consistent translations

## 2. Response Translation

### Purpose
Translate each unique response to English (for clustering) and one additional random language (for synthetic training data).

### Implementation
1. **Prepare response translation template**
   ```json
   {
     "id": "response_unique_id",
     "original": {
       "lang": "pol",
       "question": "Jakie jest zaskakujące zastosowanie dla PUSZKI?",
       "prompt": "puszka",
       "response": "jako abażur"
     },
     "translations": [
       {"lang": "eng", "response": null},
       {"lang": "ger", "response": null}  // random non-English language
     ]
   }
   ```

2. **Special handling for English originals**
   - If original is in English, select two random non-English languages

3. **Batch processing**
   - Process translations in batches to manage API costs and time
   - Implement checkpointing to resume in case of interruption

4. **Validation**
   - Implement quality checks on translations
   - Flag potentially problematic translations for manual review

## 3. Embedding Generation

### Purpose
Create semantic embeddings for responses to enable clustering of similar ideas across languages.

### Implementation
1. **Text preparation**
   ```
   Task type: {task_type}
   Question: {english_question}
   Response: {english_response}
   ```

2. **Embedding model selection**
   - Use a multilingual embedding model (e.g., BERT-multilingual, XLM-RoBERTa, or OpenAI's text-embedding-3-large)
   - Ensure the model has strong cross-lingual alignment capabilities

3. **Storage format**
   ```json
   {
     "response_id": "unique_id",
     "formatted_text": "Task type: uses\nQuestion: What is a surprising use for a CAN?\nResponse: as a lampshade",
     "embedding": [0.123, 0.456, ...],
     "embedding_model": "text-embedding-3-large"
   }
   ```

## 4. Hierarchical Clustering

### Purpose
Group semantically similar responses together regardless of language or phrasing.

### Implementation
1. **Distance metric**
   - Cosine similarity for embedding comparison
   - Experiment with alternative metrics (Euclidean, Manhattan) for comparison

2. **Agglomerative clustering**
   - Use scikit-learn's `AgglomerativeClustering` with complete linkage
   - Store the full dendrogram for flexible cutoff selection

3. **Preliminary clustering exploration**
   - Generate clusters at various distance thresholds (0.05, 0.1, 0.15, 0.2)
   - Extract sample clusters for manual review

## 5. Manual Coding for Cluster Validation

### Purpose
Determine the optimal clustering threshold through human judgment of semantic similarity.

### Implementation
1. **Coding template**
   ```
   Pair ID: 123
   Response A: "as a lampshade"
   Response B: "to create a lamp shade"
   
   Are these responses:
   a) Functionally identical (expressing the same idea with approximately equal creativity)
   b) Similar ideas, but one is more creative
   c) Different ideas
   ```

2. **Sampling strategy**
   - Stratified sampling across distance ranges
   - Include intra-cluster and inter-cluster pairs
   - Ensure representation across languages and task types

3. **Coding process**
   - Recruit 2-3 independent coders
   - Calculate inter-rater reliability (Cohen's Kappa)
   - Determine consensus coding rules

4. **Threshold determination**
   - Plot accuracy (% of "functionally identical" pairs correctly clustered) against threshold
   - Select threshold that maximizes true positives while minimizing false positives

## 6. Cluster Finalization

### Purpose
Create the final clustered dataset with aggregated scores.

### Implementation
1. **Cluster formation**
   - Apply the selected threshold to create final clusters
   - Assign unique cluster IDs

2. **Score aggregation**
   - Calculate weighted mean target score for each cluster:
     ```
     weighted_score = sum(member.target * member.rater_count) / sum(member.rater_count)
     ```
   - Calculate aggregated rater standard deviation

3. **Final dataset structure**
   ```json
   {
     "cluster_id": "hash_value",
     "task": "uses",
     "question_en": "What is a surprising use for a CAN?",
     "prompt_en": "can",
     "target": 2.7,  // weighted average score
     "rater_count": 18,  // sum of all member rater counts
     "rater_std": 0.64,  // recalculated std based on pooled ratings
     "participant_list": ["id1", "id2", ...],  // combined list
     "n_members": 4,  // number of responses in cluster
     "members": [
       {
         "id": "original_id",
         "lang": "pol",
         "response": "jako abażur",
         "response_en": "as a lampshade",
         "target": 2.6,
         "rater_count": 10
       },
       // more members
     ]
   }
   ```

## 7. Dataset Splitting

### Purpose
Create train/validation/test splits that ensure no semantic leakage.

### Implementation
1. **Cluster-based splitting**
   - Assign entire clusters to train/val/test sets
   - Stratify by task type, language, and score distribution

2. **Split validation**
   - Verify no semantic overlap between splits using embedding similarity

## 8. Side Study: Response Classification

### Purpose
Analyze the most common response types after clustering.

### Implementation
1. **LLM-based classification**
   - Generate a taxonomy of response types (e.g., "container", "weapon", "decoration")
   - Classify cluster representatives using LLM

2. **Frequency analysis**
   - Count occurrences of each response category
   - Cross-tabulate by language, task, and average originality score

## Technical Requirements

1. **Storage**
   - Intermediary results stored in parquet format
   - Final dataset in structured JSON

2. **Compute**
   - GPU for embedding generation
   - Sufficient RAM for clustering (16+ GB recommended)

3. **Dependencies**
   - LLM API (Claude, GPT-4o)
   - Embedding model API
   - Python libraries: pandas, scikit-learn, numpy, transformers, sentence-transformers

## Validation Metrics

1. **Translation quality**
   - Random sample validation by bilingual speakers
   - BLEU score between machine translations and human translations (if available)

2. **Clustering quality**
   - Silhouette coefficient
   - Human evaluation agreement percentage
   - Adjusted Rand Index (if gold standard available)