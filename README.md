<div align="center">

# 🫁 LungAI
### AI-Powered Chest X-Ray Analysis & Explainable Decision Support

**University Graduation Project | Artificial Intelligence • Computer Vision • Full-Stack Development**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Render](https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)

[Overview](#project-overview) • [Features](#key-features) • [Screenshots](#application-showcase) • [Architecture](#system-architecture) • [Setup](#local-setup)

</div>

## Project Overview

LungAI is a collaborative university graduation project that integrates deep learning, computer vision, explainable AI (XAI), generative AI, and web development into a unified chest X-ray analysis platform.

The system accepts chest radiographs, produces image-level classifications and confidence scores, and visualizes model attention using Grad-CAM. It also includes an interactive AI assistant, downloadable PDF reports, batch image processing, analytics dashboards, and administrative activity monitoring.

The goal is to demonstrate an end-to-end AI workflow that goes beyond model training by connecting inference, interpretation, reporting, and application deployment. LungAI is an educational research prototype, not a clinically validated diagnostic system.

## Key Features

| Feature | Description |
| --- | --- |
| Chest X-ray classification | Predicts one of three supported image categories using a deep learning model. |
| Explainable AI | Displays Grad-CAM heatmaps alongside the original input, with adjustable heatmap intensity. |
| Confidence analysis | Presents per-class scores, uncertainty indicators, and review flags. |
| Input review | Flags images that cannot be reliably classified instead of always returning a disease label. |
| DataGPT | Integrated conversational AI assistant for educational discussion of scan results. |
| PDF reporting | Downloadable individual and batch analysis reports. |
| Batch processing | Processes multiple images and presents a consolidated results gallery. |
| Analytics dashboard | Displays scan totals, predicted class distributions, recent activity, and confidence summaries. |
| Role-based access control | Login interface with Admin, Doctor, and User roles. |
| Admin analytics | User metrics, filterable activity records, and audit logs. |
| Bilingual interface | Arabic language switch alongside the English interface. |
| Cloud deployment | Python web service deployed on Render during project development. |

## Deep Learning & Explainability

LungAI uses an EfficientNetV2-S image classification architecture implemented with PyTorch. The model supports three output categories:

- **Normal**
- **Lung Opacity**
- **Viral Pneumonia**

Grad-CAM provides a visual explanation of regions that influence the classification. These heatmaps describe model behavior and are not validated lesion segmentations or proof of disease.

### Confidence and review mechanism

The interface displays confidence scores for all supported classes, risk-zone indicators, uncertainty information, and review flags. An example screenshot shows a Viral Pneumonia prediction with 99.3% displayed confidence, compared with 0.4% for Normal and 0.3% for Lung Opacity.

These values are scores for one demonstration input, not overall accuracy, calibrated clinical probabilities, or evidence of clinical reliability. Dataset-level evaluation metrics are not reported here because verified test results have not been supplied.

## System Architecture

```mermaid
flowchart TD
    A[User uploads chest X-ray] --> B[Input processing and validation]
    B --> C[EfficientNetV2-S inference]
    C --> D[Class scores and prediction]
    C --> E[Grad-CAM visualization]
    D --> F[Confidence and review indicators]
    E --> G[Results interface]
    F --> G
    G --> H[PDF reports]
    G --> I[DataGPT assistant]
    G --> J[Scan history and analytics]
    K[Authentication and roles] --> G
    K --> L[Admin dashboard and audit logs]
```

*Conceptual application workflow; not a detailed implementation or clinical workflow specification.*

## Application Showcase

The following screenshots demonstrate the application interface and example outputs from the graduation project.

### 1. Authentication & Role-Based Access Control

A login interface with distinct Admin, Doctor, and User roles, providing a foundation for controlled access to application features.

![LungAI login interface](assets/screenshots/login.png)

### 2. Chest X-Ray Upload

An interactive upload interface guides users through the upload, analysis, and results stages.

![Chest X-ray upload interface](assets/screenshots/upload.png)

### 3. Classification, Grad-CAM & Decision Support

The results interface presents the predicted category, confidence score, original X-ray, adjustable Grad-CAM visualization, and model-based review indicators.

![Classification result and Grad-CAM visualization](assets/screenshots/prediction-gradcam.png)

### 4. DataGPT & PDF Reporting

The results page provides per-class confidence bars, a PDF report download option, and a conversational assistant for discussing the example scan. AI-generated responses are educational and require independent professional review.

![DataGPT assistant and class confidence scores](assets/screenshots/datagpt.png)

### 5. Scan Analytics Dashboard

The analytics dashboard summarizes completed scans, predicted disease categories, recent scan activity, and confidence-related statistics.

![Scan analytics dashboard](assets/screenshots/analytics-dashboard.png)

### 6. Admin Analytics & Audit Logs

The administrative interface displays user counts, role breakdowns, activity metrics, and filterable audit logs to support application monitoring.

![Administrative analytics dashboard](assets/screenshots/admin-dashboard.png)

### 7. Batch Image Analysis

The batch workflow presents multiple processed images, individual predictions, confidence values, low-confidence flags, and consolidated PDF reporting.

![Batch image processing results](assets/screenshots/batch-analysis.png)

### 8. Invalid Input Handling

In this demonstration, a university logo was submitted instead of a chest X-ray. The application returned an unable-to-classify message and requested review rather than presenting a disease prediction.

This example demonstrates a review pathway; it does not establish reliable detection of every out-of-distribution or invalid image.

![Invalid image review example](assets/screenshots/invalid-image-review.png)

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Programming | Python |
| Deep learning | PyTorch, Torchvision, EfficientNetV2-S |
| Image processing | OpenCV, Pillow, NumPy |
| Explainable AI | Grad-CAM |
| Generative AI | LLM integration through Groq |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Data storage | SQLite |
| Version control | Git and GitHub |
| Deployment | Render |

## Local Setup

Clone the repository and prepare the Python environment:

```bash
git clone https://github.com/talalyaserabc-dotcom/Graduation-Project.git
cd Graduation-Project
python -m venv .venv
```

Activate the environment on Windows (CMD):

```cmd
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies if the repository includes its requirements file:

```bash
python -m pip install -r requirements.txt
```

A fully runnable instance also requires compatible trained model weights, the complete application files, appropriate environment configuration, and an API key for enabled LLM features. Follow the application's actual configuration before launching. Do not commit secrets or real patient information.

These setup commands describe the environment preparation workflow; execution of the complete application has not been independently verified for this repository snapshot.

## Cloud Deployment

The project was deployed as a Python web service on Render. A supplied deployment record shows a successful deployment on April 11, 2026. Current public demo availability has not been verified.

## Engineering Highlights

- End-to-end integration of model inference into a web application.
- Visual interpretation of predictions using explainable AI.
- Confidence-aware review workflows and invalid-input handling.
- Integration of conversational AI and report generation.
- Single-image and multi-image analysis workflows.
- Analytics dashboards and administrative audit logging.
- Git-based collaboration and cloud deployment.

## Future Improvements

- Publish reproducible dataset-level evaluation results and confusion matrices.
- Evaluate confidence calibration and performance on independent datasets.
- Strengthen invalid-image detection and uncertainty evaluation.
- Improve accessibility, privacy controls, and application security.
- Validate usability and clinical suitability through appropriate expert review before any real-world medical use.

## Academic Context

Developed as a collaborative university graduation project. This repository showcases the team's integration of artificial intelligence, computer vision, explainable AI, generative AI, analytics, and software engineering.

## Medical Disclaimer

LungAI is intended for academic demonstration and research only. It is not a clinically validated medical device and must not be used as a substitute for professional diagnosis, treatment, or medical advice. Model predictions, heatmaps, generated reports, and conversational AI responses require appropriate human review.

---

<div align="center">

**LungAI — Connecting Computer Vision, Explainable AI & Web Engineering**

</div>
