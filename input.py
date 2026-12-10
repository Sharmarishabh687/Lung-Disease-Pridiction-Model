import joblib
import numpy as np

# Load the trained ensemble model
model = joblib.load("lung_cancer_model.pkl")

def predict_lung_cancer():
    print("\n===== Answer the asked questions =====\n")

    try:
    
        gender = int(input("Gender (1 = Male, 0 = Female): "))
        age = int(input("Age (0–100): "))
        smoking = int(input("Smoking (1 = Yes, 0 = No): "))
        yellow_fingers = int(input("Yellow Fingers (1 = Yes, 0 = No): "))
        anxiety = int(input("Anxiety (1 = Yes, 0 = No): "))
        peer_pressure = int(input("Peer Pressure (1 = Yes, 0 = No): "))
        chronic = int(input("Chronic Disease (1 = Yes, 0 = No): "))
        fatigue = int(input("Fatigue (1 = Yes, 0 = No): "))
        allergy = int(input("Allergy (1 = Yes, 0 = No): "))
        wheezing = int(input("Wheezing (1 = Yes, 0 = No): "))
        alcohol = int(input("Alcohol Consuming (1 = Yes, 0 = No): "))
        coughing = int(input("Coughing (1 = Yes, 0 = No): "))
        short_breath = int(input("Shortness of Breath (1 = Yes, 0 = No): "))
        swallowing = int(input("Swallowing Difficulty (1 = Yes, 0 = No): "))
        chest_pain = int(input("Chest Pain (1 = Yes, 0 = No): "))

    except ValueError:
        print("\n Invalid input — enter only 0 or 1.")
        return

   
    anx_yel = anxiety * yellow_fingers

   
    features = np.array([[
        yellow_fingers,anxiety,peer_pressure,chronic,fatigue,allergy,wheezing,alcohol,coughing,swallowing,chest_pain,anx_yel
    ]])

    result = model.predict(features)[0]

    print("\n=========== RESULT ===========\n")

    if result == 1:
        print("⚠ HIGH RISK OF LUNG CANCER")
    else:
        print("✔ LOW RISK OF LUNG CANCER")



predict_lung_cancer()
