"""Module for doing the training of the models."""

# Built-in/Generic Imports
import logging

# Libs
import numpy as np
import pandas as pd

import sklearn.ensemble
import sklearn.linear_model
import sklearn.metrics
import sklearn.neighbors
import sklearn.pipeline
import sklearn.preprocessing
import sklearn.svm
from scipy.special import expit
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Own modules
from eeg_machine.classification.bagged_ridge import BaggedRidge
from eeg_machine.datasets import dataset

seizure_logger = logging.getLogger(__name__)


def get_model_class(method):
    """
    Returns the class associated with a method string.
    :param method: A string describing the method to use.
    :return: A class corresponding to the method.
    """
    if method == 'logistic':
        return sklearn.linear_model.LogisticRegression
    elif method == 'svm':
        return sklearn.svm.SVC
    elif method == 'mirowski-svm':
        return sklearn.svm.SVC
    elif method == 'sgd':
        return sklearn.linear_model.SGDClassifier
    elif method == 'random-forest':
        return sklearn.ensemble.RandomForestClassifier
    elif method == 'nearest-centroid':
        return sklearn.neighbors.NearestCentroid
    elif method == 'knn':
        return sklearn.neighbors.KNeighborsClassifier
    elif method == 'bagging':
        return sklearn.ensemble.BaggingClassifier
    elif method == 'xgboost':
        import xgboost  # Imported only when used, because on a Mac it needs a separate install of libomp
        return xgboost.XGBClassifier
    elif method == 'bagged-ridge':
        return BaggedRidge
    elif method == 'ensemble':
        return create_ensemble
    else:
        raise NotImplementedError("Method {} is not supported".format(method))


def create_ensemble(random_state=None):
    """
    Returns a model which averages the probabilities of a logistic regression and XGBoost. The settings are fixed, they
    come from the experiments on the Kaggle data and suit averaged windows (--average-windows).
    """
    import xgboost
    logistic = sklearn.pipeline.make_pipeline(sklearn.preprocessing.StandardScaler(),
                                              sklearn.linear_model.LogisticRegression(alpha=20, max_iter=1000))
    trees = xgboost.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, colsample_bytree=0.1, max_bin=32,
                                  n_jobs=1, random_state=random_state)
    return sklearn.ensemble.VotingClassifier([('logistic', logistic), ('xgboost', trees)], voting='soft')


def get_model(method, training_data_x, training_data_y, model_params=None, random_state=None):
    """
    Returns a dictionary with the model and cross-validation parameter grid for the model named *method*.
    :param method: The classification method to use.
    :param training_data_x: The training data.
    :param training_data_y: The predictor for the training data (the class label).
    :param model_params: If given, will override the default model parameters for the grid search.
    :param random_state: If given it will be used as a constant random seed for the classifiers which supports it.
    :return: A dictionary with the keys 'estimator' and 'param_grid' which can be used for the grid search to select
             the parameters of the model.
    """
    param_grid = dict()  # This is the parameter grid which the grid search will go over
    min_c = sklearn.svm.l1_min_c(training_data_x, training_data_y, loss='log')

    if method == 'logistic':
        clf = sklearn.linear_model.LogisticRegression(random_state=random_state)
        # alpha is the regularization strength (1/C in older scikit-learn versions), spaced evenly on a log scale to
        # cover everything from strong to weak. An l1_ratio of 0 or 1 gives a pure L2 or L1 penalty
        param_grid = {'alpha': 1 / np.geomspace(min_c, 1e5, 10), 'l1_ratio': [0, 1]}

    elif method == 'svm':
        clf = sklearn.svm.SVC(class_weight='balanced', cache_size=1000)
        param_grid = [{'kernel': ['rbf'], 'gamma': ['auto', 1e-1, 1e-3],
                       'C': np.linspace(min_c, 1000, 3)}]

    elif method == 'mirowski-svm':
        clf = sklearn.svm.SVC(class_weight='balanced')
        # Below are the parameters used by Mirowski et.al
        # param_grid =  [{'kernel': ['rbf'], 'C': [min_c, 2**3, 2**6, 2**9],
        #                 'gamma': [2**(-13), 2**(-7), 0.5]}]
        # Fine-tuning based on the parameters found above
        param_grid = [{'kernel': ['rbf'], 'C': 64*np.linspace(1/4, 4, 4),
                       'gamma': 0.0001220703125 * np.linspace(1/4, 4, 4)}]

    elif method == 'sgd':
        clf = sklearn.linear_model.SGDClassifier()
        param_grid = [{'loss': ['hinge', 'log_loss'],
                       'penalty': ['l1', 'l2', 'elasticnet'],
                       'alpha': [0.0001, 0.001, 0.01, 0.1]}]

    elif method == 'random-forest':
        clf = sklearn.ensemble.RandomForestClassifier()
        param_grid = [{'max_features': ['sqrt', 'log2'],
                       'n_estimators': [10, 100, 1000],
                       'criterion': ['gini', 'entropy']}]

    elif method == 'nearest-centroid':
        clf = sklearn.neighbors.NearestCentroid()
        param_grid = [{'shrink_threshold': [None]},
                      {'shrink_threshold': np.linspace(0.2, 2, 10)}]

    elif method == 'knn':
        clf = sklearn.neighbors.KNeighborsClassifier()
        param_grid = [{'algorithm': ['ball_tree', 'kd_tree', 'brute'],
                       'n_neighbors': range(1, 5)}]

    elif method == 'bagging':
        base = sklearn.svm.SVC(
            class_weight='balanced', cache_size=1000,
            kernel='rbf', C=500, random_state=random_state)
        if model_params is not None:
            model_params = {'max_samples': 0.5, **model_params}

        clf = sklearn.ensemble.BaggingClassifier(
            estimator=base)
        param_grid = [{'n_estimators': [10, 20],
                       'bootstrap_features': [True, False]}]

    elif method == 'xgboost':
        import xgboost
        # The grid search already runs in parallel, so each model uses a single thread
        clf = xgboost.XGBClassifier(n_jobs=1, random_state=random_state)
        param_grid = [{'n_estimators': [100, 300],
                       'max_depth': [2, 4, 6],
                       'learning_rate': [0.03, 0.1]}]

    elif method == 'bagged-ridge':
        clf = BaggedRidge(random_state=random_state)
        param_grid = {}  # Nothing to search

    elif method == 'ensemble':
        clf = create_ensemble(random_state)
        param_grid = {}  # Nothing to search

    else:
        raise NotImplementedError("Method {} is not supported".format(method))

    # Model params overrides the default param_grid
    if model_params is not None:
        # The grid search needs a list of values for every parameter, so wrap single values
        param_grid = {name: value if isinstance(value, (list, tuple)) else [value]
                      for name, value in model_params.items()}

    return dict(estimator=clf, param_grid=param_grid)


def get_cv_generator(training_data, do_segment_split=True):
    """
    Returns a cross validation generator.
    :param training_data: The training data to create the folds from.
    :param do_segment_split: If True, all the segments of a recording will be in the same fold.
    :return: A generator which can be used by the grid search to generate cross validation folds.
    """
    if do_segment_split:
        return dataset.RecordingCrossValidator(training_data, n_splits=10)

    # Every fold needs at least one sample of each class
    return StratifiedKFold(n_splits=min(10, training_data['Preictal'].value_counts().min()))


def train_model(interictal,
                preictal,
                method='logistic',
                training_ratio=0.8,
                do_segment_split=True,
                processes=1,
                cv_verbosity=2,
                model_params=None,
                random_state=None,
                no_crossvalidation=False):
    """
    Trains a model on the provided data. If requested it will perform cross-validation experiments on the data
    and report performance measurements.
    :param interictal: A dataframe containing the interictal data
    :param preictal: A dataframe containing the preictal data
    :param method: A String describing the method to be used. See function get_model_class for valid values.
    :param training_ratio: The ratio of the data that will be used for the training set
    :param do_segment_split: Do the validation splits by whole recordings
    :param processes: Number of processes to use for the cross-validation experiments.
    :param cv_verbosity: The verbosity level for the cross-validation experiments
    :param model_params: A dict containing the parameters to be passed to the model
    :param random_state: A constant which will seed the random number generators if given.
    :param no_crossvalidation: If True, no cross-validation will be performed. In this case, model_params should be set.
    :return: A trained classifier model.
    """
    if random_state is not None:
        np.random.seed(random_state)

    if no_crossvalidation:
        clf_class = get_model_class(method=method)
        clf = clf_class()
        if model_params is not None:
            clf.set_params(**model_params)
        training_data = dataset.merge_interictal_preictal(interictal, preictal)
        training_x = training_data.drop('Preictal', axis=1)
        training_y = training_data['Preictal']

        seizure_logger.info("Fitting data to a {} model".format(method))
        clf.fit(training_x, training_y)
    else:
        training_data, test_data = dataset.split_experiment_data(interictal,
                                                                 preictal,
                                                                 training_ratio=training_ratio,
                                                                 do_segment_split=do_segment_split,
                                                                 random_state=random_state)
        test_data_x = test_data.drop('Preictal', axis=1)
        test_data_y = test_data['Preictal']

        seizure_logger.info("Shapes after splitting experiment data:")
        seizure_logger.info("test_data_x: {}".format(test_data_x.shape))
        seizure_logger.info(test_data_x.head(10))
        seizure_logger.info("test_data_y: {}".format(test_data_y.shape))
        seizure_logger.info(test_data_y.head(10))

        clf = select_model(training_data, method=method,
                           do_segment_split=do_segment_split,
                           processes=processes,
                           cv_verbosity=cv_verbosity,
                           model_params=model_params,
                           random_state=random_state)

        report = get_report(clf, test_data_x, test_data_y)
        seizure_logger.info(report)

    return clf


def refit_model(interictal, preictal, clf):
    """
    Fits the classifier *clf* to the given preictal and interictal data.

    :param interictal: The interictal training data.
    :param preictal: The preictal training data.
    :param clf: The classifier to fit. Can be either a grid search or a classifier.
    :return: The fitted classifier. A grid search is replaced by its best estimator.
    """

    training_data = dataset.merge_interictal_preictal(interictal, preictal)
    if hasattr(clf, 'best_estimator_'):
        clf = clf.best_estimator_
    return clf.fit(training_data.drop('Preictal', axis=1), training_data['Preictal'])


def predict(clf, test_data, probabilities=True):
    """
    Returns an array of predictions for the given *test_data* using the classifier *clf*.
    If *probabilities* is True and the classifier supports it, the predictions will be Preictal probabilities.
    Otherwise, the class labels are used.

    :param clf: The classifier to use.
    :param test_data: The data to predict labels for.
    :param probabilities: If True and the classifier supports it, the array will contain class probabilities. Otherwise
                          it will contain 0-1 class guesses.
    :return: An ndarray with the class predictions for the test data.
    """
    if probabilities and hasattr(clf, 'predict_proba'):
        predictions = clf.predict_proba(test_data)
        # The predictions from predict_proba is a k-dimensional array, with k
        # the number of classes. We want to take the column corresponding to the
        # class with the label 1
        if hasattr(clf, 'best_estimator_'):
            classes = clf.best_estimator_.classes_
        else:
            classes = clf.classes_
        class_index = list(classes).index(1)
        predictions = predictions[:, class_index]
    elif probabilities and hasattr(clf, 'decision_function'):
        # Models such as SVMs only give a signed distance to the decision boundary. Squash it to the range [0,1],
        # which keeps the ranking of the segments but isn't a calibrated probability.
        predictions = expit(clf.decision_function(test_data))
    else:
        predictions = clf.predict(test_data)
    return predictions


def get_report(clf, test_data_x, test_data_y):
    """
    Returns a string with a report of how the classifier *clf* does on the test data.

    :param clf: The classifier to use for calculating the scores.
    :param test_data_x: The test data observations to use for predictions.
    :param test_data_y: The test data class label to use.
    :return: A string containing a report on the performance of the classifier comparing the predicted class labels
             versus the true.
    """
    test_data_y_pred = predict(clf, test_data_x, probabilities=False)

    segment_scores = assign_segment_scores(test_data_x, clf)['Preictal']
    segment_labels = test_data_y.groupby(level='segment').first()
    segment_auc = sklearn.metrics.roc_auc_score(segment_labels, segment_scores)

    report_lines = [
        "Classification report:",
        "Best parameters set found on development set:",
        "",
        str(clf.best_estimator_),
        "",
        grid_scores(clf),
        "Detailed classification report:",
        "",
        "The model is trained on the full development set.",
        "The scores are computed on the full evaluation set.",
        "",
        "AUC of the segment scores: {:0.3f} ({} interictal and {} preictal segments)".format(
            segment_auc, (segment_labels == 0).sum(), (segment_labels == 1).sum()),
        "",
        sklearn.metrics.classification_report(test_data_y, test_data_y_pred),
        "",
        cm_report(sklearn.metrics.confusion_matrix(test_data_y, test_data_y_pred, labels=[0, 1]),
                  labels=['Interictal', 'Preictal']),
        "",
    ]
    return '\n'.join(report_lines)


def grid_scores(clf):
    """
    Returns a string with the grid scores

    :param clf: The grid search object to calculate the scores from.
    :return: A string containing a report of the grid scores for the given grid search object.
    """
    score_lines = ["Grid scores on development set:", ""]
    results = clf.cv_results_
    for params, mean, std in zip(results['params'], results['mean_test_score'], results['std_test_score']):
        score_lines.append("{:0.3f} (+/-{:0.03f}) for {}".format(mean, std/2, params))

    score_lines.append("")
    return '\n'.join(score_lines)


def select_model(training_data, method='logistic',
                 do_segment_split=True,
                 processes=1,
                 cv_verbosity=2,
                 model_params=None,
                 random_state=None):
    """
    Fits a model given by *method* to the training data.
    :param training_data: The training data to fit the model with
    :param method: A string which specifies the model to use.
    :param do_segment_split: If True, the training data will be split by recording.
    :param processes: The number of processes to use for the grid search.
    :param cv_verbosity: The verbosity level of the grid search. 0 is silent, 2 is maximum verbosity.
    :param model_params: An optional dictionary with keyword arguments to tune the grid search.
    :param random_state: A constant which will seed the random number generator if given.
    :return: The fitted grid search object.
    """

    seizure_logger.info("Training a {} model".format(method))

    training_data_x = training_data.drop('Preictal', axis=1)
    training_data_y = training_data['Preictal']

    cv = get_cv_generator(training_data, do_segment_split=do_segment_split)

    model_dict = get_model(method,
                           training_data_x,
                           training_data_y,
                           model_params=model_params,
                           random_state=random_state)
    seizure_logger.info("Running grid search using the parameters: {}".format(model_dict))
    clf = GridSearchCV(**model_dict,
                       cv=cv,
                       scoring='roc_auc',  # Uses the scores of the model, not the predicted labels
                       n_jobs=processes,
                       pre_dispatch='2*n_jobs',
                       refit=True,
                       verbose=cv_verbosity)
    clf.fit(training_data_x, training_data_y)

    return clf


def assign_segment_scores(test_data, clf):
    """
    Returns a data frame with the segments of *test_data* as indices and a 'Preictal' column with the score of each
    segment, which is the mean of the scores of its frames.

    :param test_data: A DataFrame with the unlabeled test data.
    :param clf: The classifier to use for predicting scores.
    :return: A DataFrame with one row per segment and the score in the column 'Preictal'.
    """

    predictions = predict(clf, test_data)
    df_predictions = pd.DataFrame(predictions,
                                  index=test_data.index,
                                  columns=('Preictal',))
    segment_groups = df_predictions.groupby(level='segment')
    return segment_groups.mean()


def cm_report(cm, labels, sep='\t'):
    """
    Returns a pretty printed confusion matrix as a string.
    :param cm: The confusion matrix to use. Should support subscript with pair.
    :param labels: The labels to use for the classes.
    :param sep: The separator to use between columns of the matrix.
    :return: A string with a confusion matrix given by *cm*.
    """
    width = max(len(label) for label in labels)
    cm_lines = ["Columns show what the true values(rows) were classified as."]

    # The row labels are left-justified, everything else is right-justified
    cm_lines.append(sep.join(f"{label:>{width}}" for label in ["", *labels]))
    for label, counts in zip(labels, cm):
        cm_lines.append(sep.join([f"{label:<{width}}", *(f"{count:>{width}}" for count in counts)]))

    return '\n'.join(cm_lines)
