#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd 
import numpy as np 
import boto3
from sklearn.model_selection import train_test_split
import sagemaker
from sagemaker import Session
import io
import sagemaker.amazon.common as smac 
import os 
import sagemaker.amazon.amazon_estimator as get_image_uri


# In[2]:


df = pd.read_csv('student-scores.csv')
df.head()


# In[3]:


df.shape


# In[11]:


y = (df['physics_score'] + df['math_score'] + df['history_score'] + df['physics_score'] + df['chemistry_score'] + df['biology_score'] + df['english_score'] + df['geography_score'])/8
y = y.reset_index(drop=True)

X = df[['weekly_self_study_hours']]
dfX1 = df[['weekly_self_study_hours']]
dfX2 = df[['absence_days']]
dfX3 = df[['extracurricular_activities']]
dfX4 = df[['part_time_job']]

# Concatenate horizontally
X = pd.concat([dfX1, dfX2,dfX3,dfX4], axis=1)


# In[12]:


X.dtypes
X = X.astype("float32")
y = y.astype("float32")


# In[7]:


X.dtypes
X
y


# In[13]:


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2)


# In[14]:


X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)


# In[15]:


y_train


# In[16]:


#y_train = y_train.iloc[:,0]
#y_test = y_test.iloc[:,0]


# In[17]:


sagemaker_session = sagemaker.Session()
bucket_name = "vinnie-linear-learner-bucket"
prefix = "linear-learner"
role = sagemaker.get_execution_role()


# In[18]:


X_train = np.array(X_train)


# In[19]:


buf = io.BytesIO()
smac.write_numpy_to_dense_tensor(buf,X_train,y_train)
buf.seek(0)


# In[20]:


key = "student-data"

boto3.resource('s3').Bucket(bucket_name).Object(os.path.join(prefix,'train',key)).upload_fileobj(buf)

s3_train_data=f"s3://{bucket_name}/{prefix}/train/{key}"

print("Data upload",s3_train_data)


# In[21]:


#convert X_train into numpy array
X_test = np.array(X_test)
#create the buffer
buf=io.BytesIO() 
smac.write_numpy_to_dense_tensor(buf,X_test,y_test)
buf.seek(0)
#define the name of the file
key="student-data-test"

#code to upload in s3
boto3.resource('s3').Bucket(bucket_name).Object(os.path.join(prefix,'test',key)).upload_fileobj(buf)

#path of our data
s3_train_data=f"s3://{bucket_name}/{prefix}/test/{key}"

print("Data uploaded",s3_train_data)


# In[22]:


#output location
output_location=f"s3://{bucket_name}/{prefix}/output"
output_location


# In[23]:


#bring the container
container=sagemaker.image_uris.retrieve("linear-learner",boto3.Session().region_name)


# In[24]:


#define the estimatior
linear=sagemaker.estimator.Estimator(container,role,instance_count=1,instance_type="ml.c4.xlarge",output_path=output_location,sagemaker_session=sagemaker_session)


# In[27]:


linear.set_hyperparameters(feature_dim=4,predictor_type="regressor",mini_batch_size=4,epochs=6,num_models=32,loss="absolute_loss")


# In[28]:


linear.fit({"train":s3_train_data})


# In[29]:


#deploy the model
linear_regresor=linear.deploy(initial_instance_count=1,instance_type='ml.m4.xlarge')


# In[31]:


linear_regresor.serializer=sagemaker.serializers.CSVSerializer()
linear_regresor.deserializer=sagemaker.deserializers.JSONDeserializer()


# In[32]:


results = linear_regresor.predict(X_test)


# In[33]:


results


# In[34]:


predictions=np.array([i["score"] for i in results["predictions"]])


# In[35]:


predictions


# In[37]:


from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import numpy as np


print(f"R-squared: {r2_score(y_test, predictions):.2f}")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, predictions):.2f}")
print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, predictions):.2f}")
print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, predictions)):.2f}")


# In[38]:


linear_regresor.delete_endpoint()


# In[ ]:




