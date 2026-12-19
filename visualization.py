
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Titanic dataset
df = pd.read_csv("train.csv")

# Set graph style
sns.set_theme(style="whitegrid")

# Graph 1: Survival Count
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Survived")
plt.title("Titanic Passenger Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.xticks([0, 1], ["Not Survived", "Survived"])
plt.tight_layout()
plt.savefig("survival_count.png")
plt.show()

# Graph 2: Survival by Gender
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.tight_layout()
plt.savefig("survival_by_gender.png")
plt.show()

# Graph 3: Survival by Passenger Class
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.tight_layout()
plt.savefig("survival_by_class.png")
plt.show()

# Graph 4: Age Distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="Age", bins=25, kde=True)
plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()

# Final message
print("All graphs generated successfully!")
print("Graph images are saved in the project folder.")
