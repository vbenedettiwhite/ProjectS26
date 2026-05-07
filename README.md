# ProjectS26

This project focuses on my phone screen time throughout an approximately 3 month period.

During this time, I recorded most of the data, however I missed a little less than a months worth of data

### Data cleaning:

For my data, I first combined my phone screen time data with my laptop screen time data.  
Then I made a dataframe with all the data, one with only the rows with empty values, and then one without the empty values.
I used the dataframe without the empty values to make a linear regression model that predicts phone screen time based on laptop screen time.

To fill the instances without phone screen time data, I used both the mean screen time from the dataframe without the missing values, and the linear regression model to weigh the mean.
So it is not just filled with the mean, and it is not just a prediction from the linear regression model. I chose to fill the other features for phone  screen time with just the mean of their values. 


### Classification:

For the classification, I used both a knn classifier and a decision tree classifier, to see how they would classify my dataset's most used app feature.  
The function in my utils file first scales the X data, splits the data into training and testing sets, and then creates both a KNN classifier and a decision tree classifier. Then it prints the accuracy score of both. The accuracy was usually pretty high, but this is partially because even if they predict instagram every time, it will already be at a high accuracy, approximately 75%. So the high accuracy is not super crazy. 

I also made a linear regression model to predict screen time, and I dropped the attributes notifications and unlocks, because their correlation was not super high, and I ended up getting an R2 score of .09.

### Conclusion

My classifiers were generally accurate, I think because I had so little data, and not many features. In the future, I might want to look at days when I had a big test or project due, and how my screen time was affected by that.

Github repositories used:  
[U6](https://github.com/MacIsaac-GU-CPSC222/U6-Statistically-Analyzing-Data/tree/master)  
[DA7](https://github.com/MacIsaac-GU-CPSC222/DAs/blob/main/DA7-Machine-Learning.ipynb)


To run the program, run Technical_Report.ipynb with utils.py and the csv files.


