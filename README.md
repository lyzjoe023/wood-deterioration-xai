Wood Deterioration XAI Demo

This repository contains the interactive Explainable AI (XAI) demo developed for my master project on wood deterioration classification. The goal of this tool is to make the model’s decision process visible and interpretable for architecture students, preservation researchers, and cultural heritage professionals.


Live Demo

1.The web-based demo can be accessed here:
https://wood-deterioration-xai.streamlit.app

2.User study for Human baseline in figma:
https://www.figma.com/board/c3X5fCzqMLJXjdL0G3QA0N/XAI-An-AI-Literacy-Oriented-Explainable-System-for-Heritage-Learning?node-id=4-60&t=R7jeAQttnHNDevNm-1

3. Google Form
https://docs.google.com/forms/d/1CiDZEFhV8Nckq5ugcrwjJdDgrVOUCnxygeVrZK2gmHM/edit

No installation is required. Users can upload a JPG/PNG image of wood and immediately view classification results and model explanations.


Overview

The system includes a trained convolutional neural network (CNN) for recognizing five types of wood deterioration:

Biological Growth

Insect Damage

Insufficient Structure

Moisture Damage

Weathering

To enhance interpretability, the interface provides:

Grad-CAM heatmaps showing model attention

SHAP visualizations revealing pixel-level contributions

Glossary descriptions for the predicted deterioration type

Class probability distribution for each prediction

This demo is intended as a learning and evaluation tool to compare human and AI reasoning when assessing wood deterioration conditions.



How to Use

Open the live demo link.

Upload a JPG/PNG image of wood.

View the predicted deterioration category and confidence scores.

Explore Grad-CAM and SHAP visual explanations.

Compare the model’s highlighted regions with your own visual judgment.

Repository Structure
app.py                     
model/
    wood_deterioration_classifier_converted.keras   
requirements.txt           

