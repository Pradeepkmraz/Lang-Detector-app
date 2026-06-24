import numpy as np  # Import NumPy for working with arrays
import pandas as pd  # Import pandas for reading and handling CSV data

data = pd.read_csv("language.csv")  # Load the dataset from the CSV file

data  # Show the loaded dataset

from sklearn.feature_extraction.text import CountVectorizer  # Import text vectorizer for converting text into numbers

from sklearn.model_selection import train_test_split  # Import function to split data into training and testing sets

from sklearn.naive_bayes import MultinomialNB  # Import the Naive Bayes classifier used for text classification

data.isnull().sum()  # Check for missing values in each column

data['language'].value_counts()  # Show how many samples belong to each language

data  # Display the dataset again

data.dtypes  # Show the data types of each column

x = np.array(data['Text'])  # Store the text data in a NumPy array
y = np.array(data['language'])  # Store the target language labels in a NumPy array

print(x)  # Print the input text samples

print(y)  # Print the language labels

cv = CountVectorizer()  # Create a text vectorizer object
x = cv.fit_transform(x)  # Convert the text data into numeric features

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)  # Split data into train and test sets

x_train  # Show the training features

print(x_train)  # Print the training features

y_test  # Show the test labels

model = MultinomialNB()  # Create the machine learning model

model.fit(x_train, y_train)  # Train the model on the training data

model.score(x_test, y_test)  # Check the model accuracy on test data

user = input("Enter a text")  # Ask the user to enter a sentence
data = cv.transform([user]).toarray()  # Convert the user's input into the same feature format used for training
output = model.predict(data)  # Predict the language of the entered text
print(output)  # Print the predicted language