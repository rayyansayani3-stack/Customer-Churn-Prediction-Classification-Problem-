import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# CUSTOMER CHURN PREDICTION
# -----------------------------

data = {
    "Age":[22,25,28,30,35,40,45,50,55,60,23,27,33,37,42,47,52,57,62,65],
    "MonthlyBill":[20,25,30,35,40,45,50,55,60,65,22,28,33,38,43,48,53,58,63,68],
    "Contract":[0,0,0,1,1,1,1,1,1,1,0,0,1,1,1,1,1,1,1,1],  # 0=Month-to-Month 1=Yearly
    "SupportCalls":[8,7,6,5,4,3,2,2,1,1,8,7,5,4,3,2,2,1,1,1],
    "Churn":[1,1,1,1,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0]
}

df = pd.DataFrame(data)

X = df[["Age","MonthlyBill","Contract","SupportCalls"]]
y = df["Churn"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X,y)

print("="*50)
print(" CUSTOMER CHURN PREDICTION SYSTEM ")
print("="*50)

while True:

    age = int(input("\nCustomer Age: "))
    bill = float(input("Monthly Bill ($): "))

    print("\nContract Type")
    print("0 = Month-to-Month")
    print("1 = Yearly")

    contract = int(input("Enter Choice: "))

    calls = int(input("Support Calls This Year: "))

    result = model.predict([[age,bill,contract,calls]])[0]
    probability = model.predict_proba([[age,bill,contract,calls]])[0]

    print("\nPrediction")
    print("-"*30)

    if result == 1:
        print("Customer Will Leave (CHURN)")
        print(f"Confidence : {probability[1]*100:.2f}%")
    else:
        print("Customer Will Stay")
        print(f"Confidence : {probability[0]*100:.2f}%")

    again = input("\nCheck Another Customer? (y/n): ")

    if again.lower() != "y":
        print("\nThank You!")
        break