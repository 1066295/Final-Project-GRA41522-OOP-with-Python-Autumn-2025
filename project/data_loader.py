"""
QUESTION 2 CODE: DataLoader class for downloading and preprocessing MNIST datasets

This module first downloads the mnist_bw and mnist_color datasets with wget, 
then loads them from disk and applies the preprocessing as specified in the project,
and loads/returns the train/test data tf.data.Dataset.from_tensor_slices() dataloader.
"""

import subprocess
import numpy as np
import pickle
import tensorflow as tf
from pathlib import Path

# Dataset URLs from utils.py
MNIST_BW_TRAIN_URL = 'https://www.dropbox.com/scl/fi/fjye8km5530t9981ulrll/mnist_bw.npy?rlkey=ou7nt8t88wx1z38nodjjx6lch&st=5swdpnbr&dl=0'
MNIST_BW_TEST_URL = 'https://www.dropbox.com/scl/fi/dj8vbkfpf5ey523z6ro43/mnist_bw_te.npy?rlkey=5msedqw3dhv0s8za976qlaoir&st=nmu00cvk&dl=0'
MNIST_BW_LABELS_URL = 'https://www.dropbox.com/scl/fi/8kmcsy9otcxg8dbi5cqd4/mnist_bw_y_te.npy?rlkey=atou1x07fnna5sgu6vrrgt9j1&st=m05mfkwb&dl=0'

MNIST_COLOR_TRAIN_URL = 'https://www.dropbox.com/scl/fi/w7hjg8ucehnjfv1re5wzm/mnist_color.pkl?rlkey=ya9cpgr2chxt017c4lg52yqs9&st=ev984mfc&dl=0'
MNIST_COLOR_TEST_URL = 'https://www.dropbox.com/scl/fi/w08xctj7iou6lqvdkdtzh/mnist_color_te.pkl?rlkey=xntuty30shu76kazwhb440abj&st=u0hd2nym&dl=0'
MNIST_COLOR_LABELS_URL = 'https://www.dropbox.com/scl/fi/fkf20sjci5ojhuftc0ro0/mnist_color_y_te.npy?rlkey=fshs83hd5pvo81ag3z209tf6v&st=99z1o18q&dl=0'

# The DataLoader class encapsulates all dataset–related behaviour.
# By following the object-oriented design examples from the lectures
# (like CashRegister, BankAccount)
# Any code that trains a model only calls this public interface and does
# not need to know *how* the data are stored on disk.
class DataLoader:
    """
    Handle downloading, preprocessing and batching of MNIST data.

    Parameters:
        dset : {'mnist_bw', 'mnist_color'}, Dataset name.
        batch_size : int, Mini-batch size for tf.data.
        version : str, Key for colour MNIST (m0 to m4). Ignored for black-and-white dataset, keeping a single uniform interface.
        root_dir : Path or str, Directory where data files are downloaded.
    """    
    #I reason that this entire class is a good example of encapsulation. Because It bundles all the data-handling logic (state and 
    #behavior) into one self-contained unit. This follows the Single Responsibility Principle,
    #separating the concern of data loading from the concern of model training.
    
    
    def __init__(self, dset, batch_size, version='m0'):
        # The constructor initializes the object's state 
        # (instance variables) and Stores configuration & validates the dataset
        self.dset = dset
        self.batch_size = batch_size
        self.version = version
        self.root_dir = Path(".")
        
        if dset not in ['mnist_bw', 'mnist_color']:
            raise ValueError(f"Dataset must be 'mnist_bw' or 'mnist_color', got {dset}")
    
    def download(self):
        """
        Ensures that all required files exist in root_dir.

        Missingfiles are downloaded with wget using 
        the URLs provided in the starter code (utils.py).
        Existing files are left untouched.
        """
        #This is part of the class's public interface. 
        #The train_vae.py script can call this without knowing how it downloads (wget, file paths, etc). 
        #Which is the implementation detail I am hiding.
        
        if self.dset == 'mnist_bw':
            urls = {
                "train": MNIST_BW_TRAIN_URL,
                "test": MNIST_BW_TEST_URL,
                "labels": MNIST_BW_LABELS_URL,
            }
            paths = {
                "train": self.root_dir / "mnist_bw_train.npy",
                "test": self.root_dir / "mnist_bw_test.npy",
                "labels": self.root_dir / "mnist_bw_labels.npy",
            }
        else:
            urls = {
                "train": MNIST_COLOR_TRAIN_URL,
                "test": MNIST_COLOR_TEST_URL,
                "labels": MNIST_COLOR_LABELS_URL,
            }
            paths = {
                "train": self.root_dir / "mnist_color_train.pkl",
                "test": self.root_dir / "mnist_color_test.pkl",
                "labels": self.root_dir / "mnist_color_labels.npy",
            }
        # Download train/test/labels data if missing
        for key in ["train", "test", "labels"]:
            if not paths[key].exists():
                print(f"Downloading {self.dset} {key} data.")
                subprocess.run(["wget", "-O", str(paths[key]), urls[key]], check=True)
            
            

    def _load_raw_train(self):
        """
        Load raw training datam without any preprocessing.
        
        Returns numpy array of raw training data
        """
        # Using the single underscore `_` prefix to mark this as 
        # a private helper method. This is a core part of encapsulation,
        # as we are hiding the implementation details.
        # This method is not meant to be called by code outside this class.
        
        if self.dset == 'mnist_bw':
            train_path = self.root_dir / "mnist_bw_train.npy"
            if not train_path.exists():
                raise FileNotFoundError(f"Training data not found at {train_path}. Run download() first.")
            return np.load(train_path)
        else:  # mnist_color
            train_path = self.root_dir / "mnist_color_train.pkl"
            if not train_path.exists():
                raise FileNotFoundError(f"Training data not found at {train_path}. Run download() first.")
            with open(train_path, 'rb') as f:
                data_dict = pickle.load(f)
            # Color MNIST is stored as a dictionary with version keys (m0, m1, etc.)
            if isinstance(data_dict, dict):
                if self.version in data_dict:
                    return data_dict[self.version]
                else:
                    # If version key not found, try common keys
                    if 'train' in data_dict:
                        return data_dict['train']
                    elif 'data' in data_dict:
                        return data_dict['data']
                    else:
                        # Try to get the first value if it's a dict
                        first_key = list(data_dict.keys())[0]
                        print(f"Warning: Version '{self.version}' not found. Using '{first_key}' instead.")
                        return data_dict[first_key]
            else:
                # If it's not a dict, return as is
                return data_dict
    
    def _load_raw_test(self):
        """
        Load raw test data, withoit any preproccessing.
        
        Returns numpy array of raw test data
        """
        #Yet another private helper method for internal class use.
        
        if self.dset == 'mnist_bw':
            test_path = self.root_dir / "mnist_bw_test.npy"
            if not test_path.exists():
                raise FileNotFoundError(f"Test data not found at {test_path}. Run download() first.")
            return np.load(test_path)
        else:  # mnist_color
            test_path = self.root_dir / "mnist_color_test.pkl"
            if not test_path.exists():
                raise FileNotFoundError(f"Test data not found at {test_path}. Run download() first.")
            with open(test_path, 'rb') as f:
                data_dict = pickle.load(f)
            # Color MNIST is stored as a dictionary with version keys (m0, m1, etc.)
            if isinstance(data_dict, dict):
                if self.version in data_dict:
                    return data_dict[self.version]
                else:
                    # If version key not found, try common keys
                    if 'test' in data_dict:
                        return data_dict['test']
                    elif 'data' in data_dict:
                        return data_dict['data']
                    else:
                        # Try to get the first value if it's a dict
                        first_key = list(data_dict.keys())[0]
                        print(f"Warning: Version '{self.version}' not found. Using '{first_key}' instead.")
                        return data_dict[first_key]
            else:
                # If it's not a dict, return as is
                return data_dict
    
    def _preprocess_bw(self, data):
        """
        
        Preprocesses BW MNIST by flattenning to shape (N, 784)
        and scalling pixel values to [0, 1].
        """
        #This is a private helper method. it encapsulates the specific 
        #preprocessing logic for the black-and-white dataset.
        
        # Flatten to (N, 784)
        data = data.reshape(data.shape[0], -1)
        # Normalize to [0, 1]
        data = data.astype(np.float32) / 255.0
        return data
    
    def _preprocess_color(self, data):
        """
        Preprocess color MNIST data.

        As no further preprocessing is needed, it only ensures the correct dtype and shape.
        which is `float32` dtype and shape (N, 28, 28, 3)
        
        Arguments: data: Raw data array, shape (N, 28, 28, 3)
            
        Returns Preprocessed data, shape (N, 28, 28, 3) as float32
        """
        #This is another private helper method. It encapsulates the (minimal)
        #preprocessing logic for the color dataset.
        
        # Convert to numpy array if not already
        if not isinstance(data, np.ndarray):
            data = np.array(data)
        # Cast to float32 - no scaling needed per project description
        data = data.astype(np.float32)
        return data
    
    def get_training_data(self):
        f"""
        Build the tf.data.Dataset for training.

        process: load -> preprocess -> from_tensor_slices -> batch -> prefetch
        Returning a tf.data.Dataset for training.
        """
        #This is the main public interface for 
        #the training script. It orchestrates the calls to all the 
        #private helper methods (_load_raw_train, _preprocess_bw, etc.) 
        #and returns the ready to use tf.data.Dataset.
        
        data = self._load_raw_train()
        
        if self.dset == 'mnist_bw':
            data = self._preprocess_bw(data)
        else:  # mnist_color
            data = self._preprocess_color(data)
        
        dataset = tf.data.Dataset.from_tensor_slices(data)
        dataset = dataset.shuffle(buffer_size=10000)
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def get_test_data(self):
        """
        Build the tf.data.Dataset for evaluation with the same
        preprocessing and batching as used for training.
        Returns a tf.data.Dataset for evaluation.
        """
        #This is Another key part of the public interface.
        
        data = self._load_raw_test()
        
        if self.dset == 'mnist_bw':
            data = self._preprocess_bw(data)
        else:  # mnist_color
            data = self._preprocess_color(data)
        
        dataset = tf.data.Dataset.from_tensor_slices(data)
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset