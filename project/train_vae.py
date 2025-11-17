"""
QUESTION 1.f) CODE: Training and evaluation script for the VAE

This script first parses command-line arguments (argparse), then uses DataLoader to obtain train/test datasets.
Afterwards it builds encoder/decoder architectures and instantiates the VAE and optimizer. it trains using utils.py,
and finally creates t-SNE plots and prior/posterior samples for the report.
"""
#This script acts as the client or tester file. 
#Its job is to use the objects we defined in other files. 
#It demonstrates how our OOP design (especially encapsulation in DataLoader)
#leads to a much cleaner and more readable training script.

import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from sklearn.manifold import TSNE
from vae_classes import Encoder, Decoder, VAE
from data_loader import DataLoader
from mpl_toolkits.axes_grid1 import ImageGrid


def plot_grid_png(images, N=10, C=10, figsize=(24., 28.), filename='output.png'):
    fig = plt.figure(figsize=figsize)
    grid = ImageGrid(fig, 111,
                     nrows_ncols=(N, C),
                     axes_pad=0,
                     )
    
    for ax, im in zip(grid, images):
        if len(im.shape) == 2 or (len(im.shape) == 3 and im.shape[2] == 1):
            ax.imshow(im.squeeze())
        else:
            ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()


def parse_args():
    """
    Parse command-line arguments.
    
    Returns argparse.Namespace with parsed arguments
    """
    # My reasoning: This is good procedural programming, making the script 
    # flexible and runnable from the command line. Also it is required by the project.
    
    parser = argparse.ArgumentParser(description='Train VAE on MNIST dataset')
    parser.add_argument('--dset', type=str, default='mnist_bw',
                        choices=['mnist_bw', 'mnist_color'],
                        help='Dataset to use: mnist_bw or mnist_color')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--latent_dim', type=int, default=None,
                        help='Latent dimension (default: 20 for bw, 50 for color)')
    parser.add_argument('--beta', type=float, default=1.0,
                        help='Beta-VAE parameter (default: 1.0 as ELBO is when beta = 1.0)')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate for Adam optimizer')
    parser.add_argument('--version', type=str, default='m0',
                        help='Version for color MNIST (m0-m4)')
    parser.add_argument('--visualize_latent', action='store_true',
                        help='Visualize latent space using t-SNE')
    parser.add_argument('--generate_from_prior', action='store_true',
                        help='Generate images by sampling z from prior p(z)')
    parser.add_argument('--generate_from_posterior', action='store_true',
                        help='Generate images by sampling z from posterior q(z|x)')
    
    return parser.parse_args()


def main():
    """
    Main training function.
    """
    args = parse_args()
    
    # Set default latent dimensions if not provided
    if args.latent_dim is None:
        if args.dset == 'mnist_bw':
            latent_dim = 20
        else:
            latent_dim = 50
    else:
        latent_dim = args.latent_dim
    
    # this Creates Data_Loader by object instantiation. 
    # We are creating an instance of our DataLoader class.
    data_loader = DataLoader(dset=args.dset, batch_size=args.batch_size,
                             version=args.version)
    
    # Downloads data if needed
    # This is the benefit of encapsulation. 
    # We're calling the object's public method and we don't know or 
    # care (as the user) how it downloads the data, just that it does.
    data_loader.download()
    
    # Get datasets
    # Calls more public methods. The complexity of loading,
    # preprocessing, and batching is hidden inside the object.
    train_dataset = data_loader.get_training_data()
    test_dataset = data_loader.get_test_data()
    
    # Build encoder and decoder networks based on dataset
    if args.dset == 'mnist_bw':
        # MLP encoder/decoder – now matching the default MLP in neural_networks.py
        input_shape = (28 * 28,)
        units = 400
        activation = 'relu'
        
        encoder_net = Sequential([
            layers.InputLayer(input_shape=input_shape),
            layers.Dense(units, activation=activation),
            layers.Dense(2 * latent_dim)
        ])
        output_dim = 28 * 28
        decoder_net = Sequential([
            layers.InputLayer(input_shape=(latent_dim,)),
            layers.Dense(units, activation=activation),
            layers.Dense(output_dim),
        ])
    else:
        # CNN encoder/decoder for color images (already matching neural_networks.py)
        input_shape = (28, 28, 3)
        filters = 32
        kernel_size = 3
        strides = 2
        activation = 'relu'
        encoder_net = Sequential([
            layers.InputLayer(input_shape=input_shape),
            layers.Conv2D(filters=filters, kernel_size=kernel_size, strides=strides,
                          activation=activation, padding='same'),
            layers.Conv2D(filters=2 * filters, kernel_size=kernel_size, strides=strides,
                          activation=activation, padding='same'),
            layers.Conv2D(filters=4 * filters, kernel_size=kernel_size, strides=strides,
                          activation=activation, padding='same'),
            layers.Flatten(),
            layers.Dense(2 * latent_dim)
        ])
        # CNN decoder for color images
        target_shape = (4, 4, 128)
        channel_out = 3
        units_decoder = np.prod(target_shape)
        decoder_net = Sequential([
            layers.InputLayer(input_shape=(latent_dim,)),
            layers.Dense(units=units_decoder, activation=activation),
            layers.Reshape(target_shape=target_shape),
            layers.Conv2DTranspose(filters=filters * 2, kernel_size=kernel_size, strides=2,
                                   padding='same', output_padding=0, activation=activation),
            layers.Conv2DTranspose(filters=filters, kernel_size=kernel_size, strides=2,
                                   padding='same', output_padding=1, activation=activation),
            layers.Conv2DTranspose(filters=channel_out, kernel_size=kernel_size, strides=2,
                                   padding='same', output_padding=1),
            layers.Activation('linear', dtype='float32'),
        ])
    
    # Create encoder and decoder
    # This is Object instantiation. We're creating concrete 
    # instances of our custom Encoder and Decoder classes.
    encoder = Encoder(encoder_net, latent_dim)
    decoder = Decoder(decoder_net, latent_dim)
    
    # Build encoder and decoder with dummy inputs to ensure variables are initialized
    if args.dset == 'mnist_bw':
        dummy_encoder_input = tf.zeros((1, 784), dtype=tf.float32)
        dummy_decoder_input = tf.zeros((1, latent_dim), dtype=tf.float32)
    else:
        dummy_encoder_input = tf.zeros((1, 28, 28, 3), dtype=tf.float32)
        dummy_decoder_input = tf.zeros((1, latent_dim), dtype=tf.float32)
    _ = encoder(dummy_encoder_input, training=False)
    _ = decoder(dummy_decoder_input, training=False)
    
    # Creating a VAE by Instantiating our final VAE object, passing in the 
    # encoder and decoder objects as dependencies.
    vae = VAE(encoder, decoder, beta=args.beta)
    
    # Building the model by calling it with a dummy input to ensure variables are initialized
    if args.dset == 'mnist_bw':
        dummy_input = tf.zeros((1, 784), dtype=tf.float32)
    else:
        dummy_input = tf.zeros((1, 28, 28, 3), dtype=tf.float32)
    _ = vae(dummy_input, training=False)
    
    # Create optimizer
    opt = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
    
    # Training loop
    for epoch in range(args.epochs):
        epoch_losses = []

        for batch in train_dataset:
            batch = tf.convert_to_tensor(batch, dtype=tf.float32)
            
            # This is the key polymorphic call.
            # We're calling the .train method on our vae object. 
            # Python's dynamic method lookup ensures 
            # that this executes the VAE.train method, which in 
            # turn triggers the entire chain of overridden methods 
            # we defined: 
            # VAE.train -> utils.train -> VAE.call -> Encoder.call and Decoder.call. 
            # This script doesn't need to know about any of that complexity and it just works.
            loss = vae.train(batch, opt)
            epoch_losses.append(float(loss.numpy()))

        avg_loss = np.mean(epoch_losses)
        print(f"Epoch {epoch + 1}/{args.epochs}, loss: {avg_loss:.4f}")
    
    # Visualize latent space if requested
    if args.visualize_latent:
        test_samples = []
        n_samples_for_tsne = 1000
        for i, batch in enumerate(test_dataset):
            test_samples.append(batch)
            if len(test_samples) * args.batch_size >= n_samples_for_tsne:
                break
        
        test_data = tf.concat(test_samples, axis=0)[:n_samples_for_tsne]
        
        # Another polymorphic call. Python finds the 
        # Encoder.call method.
        mu, log_var = vae.encoder(test_data, training=False)
        z_samples = mu.numpy()
        
        try:
            if args.dset == 'mnist_bw':
                labels_path = data_loader.root_dir / "mnist_bw_labels.npy"
            else:
                labels_path = data_loader.root_dir / "mnist_color_labels.npy"
            if labels_path.exists():
                labels = np.load(labels_path)[:n_samples_for_tsne]
            else:
                labels = None
        except Exception:
            labels = None
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        z_2d = tsne.fit_transform(z_samples)
        
        plt.figure(figsize=(10, 8))
        if labels is not None:
            scatter = plt.scatter(z_2d[:, 0], z_2d[:, 1], c=labels, cmap='tab10', alpha=0.6)
            plt.colorbar(scatter, label='Digit Label')
        else:
            plt.scatter(z_2d[:, 0], z_2d[:, 1], alpha=0.6)
        plt.title(f'Latent Space Visualization (t-SNE) - {args.dset}')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.tight_layout()
        filename = f'latent_space_{args.dset}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved latent space visualization to {filename}")
    
    # Generate samples from prior if requested
    if args.generate_from_prior:
        n_samples = 100
        
        # Calling the public method on our VAE object.
        samples_prior = vae.generate_from_prior(n_samples)
        samples_prior = samples_prior.numpy()
        
        if args.dset == 'mnist_bw':
            if len(samples_prior.shape) == 2 and samples_prior.shape[1] == 784:
                samples_prior = samples_prior.reshape(n_samples, 28, 28, 1)
            samples_prior = np.clip(samples_prior, 0, 1)
        else:
            if len(samples_prior.shape) == 2:
                samples_prior = samples_prior.reshape(n_samples, 28, 28, 3)
            samples_prior = np.clip(samples_prior, 0, 1)
        
        if args.dset == 'mnist_bw':
            filename = 'xhat_bw_prior.png'
        else:
            filename = 'xhat_color_prior.png'
        plot_grid_png(samples_prior, N=10, C=10,
                      figsize=(24., 28.), filename=filename)
        print(f"Saved prior samples to {filename}")
    
    # Generate samples from posterior if requested
    if args.generate_from_posterior:
        test_batch = next(iter(test_dataset))
        
        # Calling another public method on our VAE object.
        samples_posterior = vae.generate_from_posterior(test_batch[:100])
        samples_posterior = samples_posterior.numpy()
        
        if args.dset == 'mnist_bw':
            if len(samples_posterior.shape) == 2 and samples_posterior.shape[1] == 784:
                samples_posterior = samples_posterior.reshape(100, 28, 28, 1)
            samples_posterior = np.clip(samples_posterior, 0, 1)
        else:
            if len(samples_posterior.shape) == 2:
                samples_posterior = samples_posterior.reshape(100, 28, 28, 3)
            samples_posterior = np.clip(samples_posterior, 0, 1)
        
        if args.dset == 'mnist_bw':
            filename = 'xhat_bw_posterior.png'
        else:
            filename = 'xhat_color_posterior.png'
        plot_grid_png(samples_posterior, N=10, C=10,
                      figsize=(24., 28.), filename=filename)
        print(f"Saved posterior samples to {filename}")


if __name__ == '__main__':
    main()
