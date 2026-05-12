# 🤖 Resume Matching Engine — Redrob AI Campus Hackathon

> **Competition:** Redrob AI Campus Hackathon · Powered by McKinley Rice  
> **Type:** Individual · 60 Minutes  
> **Allowed AI:** Redrob AI only · **Libraries:** Standard only (no numpy/pandas/sklearn)

---

## 🏆 Final Output

```
JD-1 — Kakao (ML Engineer)
Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40)

JD-2 — Naver (Backend Engineer)
Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19)

JD-3 — Line (Frontend Engineer)
Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35)
```

---

## 📌 Problem Statement

Given 10 noisy resume datasets from Indian university students and 3 Job Descriptions from Korean tech companies (Kakao, Naver, Line), build a program that:

- Normalizes noisy resume skill tokens using a fixed `SKILL_ALIASES` map
- Deduplicates canonical skills per resume
- Builds a shared vocabulary from resume skills only
- Computes TF-IDF vectors for resumes
- Builds binary vectors for JDs over the same vocabulary
- Calculates cosine similarity between every resume and every JD
- Outputs the Top 3 matching candidates per JD

---

## 🧠 Implementation — Step by Step

### Step 1 — Skill Normalization
- Split raw skill string on commas
- Lowercase and strip every token
- Sort multi-word alias keys longest-first → match greedily before single tokens
- Apply `SKILL_ALIASES` exactly as provided
- Discard any token not found in the alias map

### Step 2 — Deduplication
- Maintain a `seen` set; each canonical skill appears at most once per resume

### Step 3 — Vocabulary Construction
- Union of all normalized resume skills
- Sorted alphabetically → **48 unique canonical skills**
- Same index order used for resume TF-IDF vectors and JD binary vectors

### Step 4 — TF-IDF
```
TF(skill, resume)  =  1 / N
  N = total unique skills in that resume (after dedup, count always = 1)

IDF(skill)  =  ln( 10 / df(skill) )
  df(skill) = number of resumes containing the skill
  Natural logarithm · No smoothing

TF-IDF  =  TF × IDF
```

### Step 5 — JD Binary Vectors
- JD skills normalized through the same `normalize_skills()` pipeline
- Vector entry = `1.0` if skill present in vocabulary, else `0.0`

### Step 6 — Cosine Similarity & Ranking
```
Cosine(A, B)  =  (A · B) / ( ‖A‖ × ‖B‖ )
  A = Resume TF-IDF vector
  B = JD binary vector
```
- Top 3 per JD sorted by score descending
- Ties broken alphabetically by candidate name
- Scores rounded to 2 decimal places

---

## 🔧 Technical Notes

| Concern | Decision |
|---------|----------|
| External libraries | None used — only `import math` (standard library) |
| `SKILL_ALIASES` | Used exactly as provided, not modified |
| Multi-word matching | Longest-first greedy before single-token lookup |
| IDF formula | `ln(10/df)` — natural log, no smoothing |
| Vocabulary source | Resume skills only (not JD skills) |
| JD vector type | Binary (not TF-IDF) |

---

## 📁 Files

```
resume_matcher.py   ← complete solution, single file, ~140 lines
README.md           ← this file
```

## ▶️ Run

```bash
python resume_matcher.py
```
Requires Python 3 only. No installation needed.

---

## 🗂️ Dataset Summary

| ID | Candidate | Background |
|----|-----------|------------|
| 01 | Arjun Sharma | TCS Intern · BITS Pilani CSE 2024 |
| 02 | Priya Nair | Freelance Web Developer · VIT IT 2024 |
| 03 | Rahul Gupta | Infosys SDE Intern · IIT Delhi 2023 |
| 04 | Sneha Patel | IISc Research Assistant · IIIT Hyderabad AI 2024 |
| 05 | Vikram Singh | Google SWE Intern · IIT Bombay 2024 |
| 06 | Ananya Krishnan | Full Stack Developer · NIT Trichy 2022 |
| 07 | Karan Mehta | Data Analyst · Delhi University 2023 |
| 08 | Deepika Rao | Samsung Android Intern · NSIT 2024 |
| 09 | Aditya Kumar | Frontend SDE · Flipkart / IIIT Bangalore |
| 10 | Meera Iyer | Data Science Intern · Wipro 2024 |

| JD | Company | Role |
|----|---------|------|
| JD-1 | Kakao (Seoul) | ML Engineer |
| JD-2 | Naver (Seongnam) | Backend Engineer |
| JD-3 | Line (Seoul) | Frontend Engineer |

---

## 🤖 Redrob AI Workflow (Staged Prompting)

The solution was built using **6 staged prompts** with Redrob AI, each building on validated output from the previous stage — following the recommended hackathon workflow:

| Stage | Goal |
|-------|------|
| 1 | Explore noisy tokens and identify misspellings across all 10 resumes |
| 2 | Build `normalize_skills()` with multi-word-first greedy matching |
| 3 | Validate normalization output for all 10 resumes; check edge cases |
| 4 | Implement TF-IDF with exact formulas; inspect intermediate IDF values |
| 5 | Build JD binary vectors + cosine similarity + ranking logic |
| 6 | Final cleanup — confirm `import math` is allowed (standard library); verify output |

---

*Redrob AI Campus Hackathon · Powered by McKinley Rice*
