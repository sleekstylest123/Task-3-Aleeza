# 🤖 Tech Stack Recommender
### Project 3 — AI Recommendation Logic
**DecodeLabs Industrial Training Kit | Batch 2026**

---

## 📌 Project Overview

A **content-based recommendation system** that takes a user's skills as input and recommends the most suitable **job roles** using TF-IDF vectorization and Cosine Similarity — no random guessing, pure mathematical pattern alignment.

---

## 🎯 Goal

> Match user skill profiles to job roles using algorithmic similarity logic.

---

## 📁 Project Structure

```
my-chatbot/
│
├── tech_stack_recommender.py   ← Main recommendation script
├── raw_skills.csv              ← Dataset (20 job roles + skills)
├── requirements.txt            ← Python dependencies
└── README.md                   ← This file
```

---

## ⚙️ Installation & Setup

### Step 1 — Clone or Download the Project
```bash
cd your-project-folder
```

### Step 2 — Install Required Libraries
```bash
pip install pandas scikit-learn
```
Or using the requirements file:
```bash
pip install -r requirements.txt
```

### Step 3 — Run the Script
```bash
python tech_stack_recommender.py
```

---

## 🚀 How to Use

1. Run the script
2. Enter **minimum 3 skills** one by one (e.g. Python, SQL, Docker)
3. Optionally add more skills
4. Get your **Top 3 job role recommendations** with match scores

**Example:**
```
Skill #1: Python
Skill #2: Machine Learning
Skill #3: TensorFlow
Skill #4 (optional): SQL

→ #1  Data Scientist        — 50.24%  [██████████]
→ #2  ML Engineer           — 38.10%  [███████]
→ #3  AI Engineer           — 27.45%  [█████]
```

---

## 🧠 How It Works — The Algorithm

### Architecture: IPO Model
```
INPUT  ──►  PROCESS  ──►  OUTPUT
(Skills)   (Similarity)   (Top 3 Roles)
```

### 4-Step Pipeline

| Step | Name        | Description |
|------|-------------|-------------|
| 1    | Ingestion   | Load dataset + accept user skill inputs (min 3) |
| 2    | Scoring     | Apply TF-IDF weighting + compute Cosine Similarity |
| 3    | Sorting     | Rank all job roles by similarity score (descending) |
| 4    | Filtering   | Return Top 3 matches only (prevents choice overload) |

### TF-IDF Weighting
- **TF (Term Frequency)** — how often a skill appears in a role
- **IDF (Inverse Document Frequency)** — penalizes common skills, rewards specific/rare ones
- Result: specific skills like `TensorFlow` outweigh generic ones like `software`

### Cosine Similarity
Measures the **angle** between the user's skill vector and each job role's vector.

```
Score 1.0 → Perfect match
Score 0.5 → Partial match
Score 0.0 → No overlap
```

---

## 📊 Dataset — 20 Job Roles

| # | Job Role | Key Skills |
|---|----------|-----------|
| 1 | Data Scientist | Python, SQL, Machine Learning, Statistics |
| 2 | Machine Learning Engineer | TensorFlow, PyTorch, MLOps, Docker |
| 3 | AI Engineer | NLP, Computer Vision, Transformers, LLMs |
| 4 | Data Analyst | SQL, Excel, Tableau, Power BI |
| 5 | Data Engineer | Spark, Hadoop, Kafka, ETL |
| 6 | Backend Developer | Python, Java, Django, REST APIs |
| 7 | Frontend Developer | HTML, CSS, JavaScript, React |
| 8 | Full Stack Developer | React, Node.js, Python, MongoDB |
| 9 | DevOps Engineer | AWS, Docker, Kubernetes, CI/CD |
| 10 | Cloud Architect | AWS, Azure, GCP, Terraform |
| 11 | Cybersecurity Engineer | Ethical Hacking, Linux, Cryptography |
| 12 | Mobile Developer | Flutter, Swift, Kotlin, Firebase |
| 13 | Blockchain Developer | Solidity, Ethereum, Web3 |
| 14 | Database Administrator | SQL, PostgreSQL, Oracle |
| 15 | Systems Engineer | Linux, C, C++, Embedded Systems |
| 16 | NLP Engineer | BERT, GPT, Hugging Face, SpaCy |
| 17 | Computer Vision Engineer | OpenCV, CNN, YOLO, Object Detection |
| 18 | QA Engineer | Selenium, Manual Testing, Bug Tracking |
| 19 | Product Manager | Agile, Scrum, JIRA, Roadmapping |
| 20 | UI/UX Designer | Figma, Adobe XD, Wireframing |

---

## 🛡️ Key Features

- ✅ **Cold Start Protection** — forces minimum 3 skills to ensure non-zero vector
- ✅ **Unknown Skill Warning** — alerts user if a skill is not in the dataset vocabulary
- ✅ **Zero Score Guard** — handles complete vocabulary mismatch gracefully
- ✅ **Visual Match Bar** — displays `█` progress bar for each match score
- ✅ **Top-N Filtering** — returns only Top 3 to prevent choice overload
