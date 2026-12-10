README

my_train.py
Trains segmentation models on train data in datafiles cyto_ins and nuc_ins. Outputs trained model into train_models folder. Possible models to train and their encoders included in comments. 

my_comptute_metrics_ensemble_model.py
Utilizes prior traiend models in train_models folder to test performance on the test data in datafiles cyto_ins and nuc_ins. Contains an ensemble that combines multiple models for their perfomance.
To test indivisual models, simply comment out all other models. Comment out models or uncomment to decide which models you want to test. 