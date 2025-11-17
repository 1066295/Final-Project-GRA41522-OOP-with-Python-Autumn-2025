"""
QUESTION 1.a)-1.d) CODE: VAE class implementation

This module defines:
    BiCoder: which is the shared base class for encoder/decoder,
    Encoder: maps x to (mu, log_var) for q(z|x),
    Decoder: maps z to image for p(x|z),
    VAE: combines encoder and decoder and computes the negative ELBO
         using the functions from losses.py and utils.py.
"""

import tensorflow as tf
from tensorflow.keras import layers

from losses import kl_divergence, log_diag_mvn

#QUESTION 1.a) CODE: BiCoder class implementation
class BiCoder(layers.Layer):
    """
    Base class for encoder and decoder.
    Contains common behavior and structure:
        Stores the underlying Keras network and latent dimensionality so
        subclasses only implement their specific forward mapping.
    """
    # My Reasoning: This is our custom base class or superclass. 
    # It's designed to hold shared behavior (the __init__) for the Encoder 
    # and Decoder, which promotes code re-use and follows the is-a relationship principle.

    #We're inheriting from layers.Layer so that Keras's machinery 
    #can automatically track self.trainable_variables.
    
    def __init__(self, network, latent_dim, **kwargs):
        """
        Initialize BiCoder with a network and latent dimension.

        Arguments: network: Keras Sequential model, latent_dim: Dimension of the latent space
        """
        # This is the constructor. It initializes the commmon state
        # (instance variables) that all BiCoder subclasses will need.

        super().__init__(**kwargs)
        self.network = network
        self.latent_dim = latent_dim

    def call(self, x, training=None):
        """
        Abstract-style call method.
        Subclasses must override this method.
        """
        # This is our abstract method. By raising NotImplementedError,
        # we're enforcing a contract, meaning that any class 
        # that inherits from BiCoder (like Encoder/Decoder) must
        # provide its own call method, otherwise it fails.
        raise NotImplementedError("Subclasses of BiCoder must implement call().")

#QUESTION 1.b) CODE: Encoder class implementation
class Encoder(BiCoder):
    """
    Map input images x to the parameters of q(z|x).
    """
    # This is a subclass that inherits from BiCoder. 
    # It gets the __init__ from `BiCoder` for free, so we just 
    # need to call the superclass constructor.
    
    def __init__(self, network, latent_dim, **kwargs):
        """
        Initialize Encoder.

        Arguments: network: Sequential model for encoding, latent_dim: Dimension of the latent space
        """
        super().__init__(network, latent_dim, **kwargs)

    def call(self, x, training=None):
        """
        Encode input to latent parameters (mu, log_var).

        Arguments: x: Input data tensor, training: Boolean indicating training mode

        Returns mu: Mean of latent distribution and log_var: Log variance of latent distribution
        """
        # Here we override the abstract call method from
        # BiCoder. This provides the specific implementation
        # for the encoder (mapping x to mu and log_var).
        outputs = self.network(x, training=training)
        mu, log_var = tf.split(outputs, num_or_size_splits=2, axis=-1)
        return mu, log_var

#QUESTION 1.c) CODE: Decoder class implementation
class Decoder(BiCoder):
    """
    Map latent vectors z to image space parameters for p(x|z).

    The wrapped network returns tensors with the same shape as the
    training images.
    """
    def __init__(self, network, latent_dim, **kwargs):
        """
        Initialize Decoder.

        Arguments: network: Sequential model for decoding, latent_dim: Dimension of the latent space
        """
        # This subclass also inherits from BiCoder and calls the superclass constructor, just like Encoder.
        super().__init__(network, latent_dim, **kwargs)

    def call(self, z, training=None):
        """
        Decode latent vectors into reconstructed images.

        Arguments: z: Latent code tensor of shape (batch_size, latent_dim), training: Boolean indicating training mode

        Returns mu_x: Mean of data distribution and shape (batch_size, ...)
        """
        # Overriding the call method again, but this time with the decoder's specific logic (mapping z to mu_x).
        mu_x = self.network(z, training=training)
        return mu_x

    @property
    def fixed_log_std(self):
        """
        Fixed log standard deviation for the likelihood.
        Returns a scalar tensor: log(0.75)
        """
        # My justification: Using the @property decorator. 
        # This is a clean and Pythonic way to expose a computed value as 
        # a read-only attribute (a "getter" discussed in class). The VAE.call 
        # method can now access this as self.decoder.fixed_log_std 
        # instead of self.decoder.fixed_log_std().
        sigma = 0.75
        return tf.math.log(tf.constant(sigma, dtype=tf.float32))

#QUESTION 1.d) CODE: VAE class implementation
class VAE(tf.keras.Model):
    """
    Variational Autoencoder class, composed of an Encoder and Decoder.
    Inherits from tf.keras.Model so that utils.train can use self.trainable_variables.

    The call method returns the negative ELBO, which is the sum of the reconsstruction
    and KL terms using the provided functions in losses.py and utils.py.
    """
    # Inheriting from tf.keras.Model gives us 
    # access to the whole tf.keras API and, most importantly, 
    # self.trainable_variables which aggregates variables from all 
    # child layers (our Encoder and Decoder objects).
    
    def __init__(self, encoder, decoder, latent_dim=None,
                 beta=1.0, **kwargs):
        """
        Initialize VAE with encoder, decoder, latent dimensionallity and beta parameter.

        Arguments: encoder: Encoder instance, decoder: Decoder instance
                           latent_dim: Dimension of latent space, inferred from encoder if None
                           beta: Beta coefficient for KL term
        """
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.latent_dim = latent_dim if latent_dim is not None else encoder.latent_dim
        self.beta = beta

        # Will hold the current loss tensor (negative ELBO)
        self.vae_loss = None

    def reparameterize(self, mu, log_var):
        """
        Reparameterization trick: z = mu + sigma * epsilon

        Arguments: mu: Mean of latent distribution, log_var: Log variance of latent distribution

        Returns z: Sampled latent code
        """
        eps = tf.random.normal(shape=tf.shape(mu))
        std = tf.exp(0.5 * log_var)
        z = mu + std * eps
        return z

    def call(self, x, training=None):
        """
        Forward pass of the VAE. Computes negative ELBO.
        this call function first Encodes x -> (mu, log_var), then it Samples z via reparameterize. Then, it Decodes z -> reconstruction parameters.
        Finally, it Computes KL and reconstruction terms with losses.py and then return the negative ELBO.
          
        Arguments: x: Input data, training: Boolean indicating training mode, training: Boolean indicating training mode

        Returns the total_loss: Negative ELBO (scalar tensor)
        """
        # This call method is where polymorphism shines 
        # when we call self.encoder(x), Python performs 
        # dynamic method lookup and executes the 
        # Encoder.call method. Same for self.decoder(z). 
        # This lets me compose complex behavior from our independent,inherited components.
        
        # 1. Encode
        mu, log_var = self.encoder(x, training=training)

        # 2. Reparameterize
        z = self.reparameterize(mu, log_var)

        # 3. Decode
        mu_x = self.decoder(z, training=training)

        # 4. Likelihood term: log p(x|z)
        # Flatten x and mu_x to 2D for log_diag_mvn
        x_flat = tf.reshape(x, [tf.shape(x)[0], -1])
        mu_x_flat = tf.reshape(mu_x, [tf.shape(mu_x)[0], -1])

        log_sigma_x = self.decoder.fixed_log_std  # scalar log(sigma)
        log_sigma_x = tf.cast(log_sigma_x, tf.float32)

        
        log_px_z = log_diag_mvn(
            x=x_flat,
            mu=mu_x_flat,
            log_sigma=log_sigma_x
        )

        # 5. KL term: KL(q(z|x) || p(z))
        kl = kl_divergence(mu, log_var)

        # 6. Take expectations (means over batch)
        recon_mean = tf.reduce_mean(log_px_z)
        kl_mean = tf.reduce_mean(kl)

        # 7. Loss = beta * KL - E[log p(x|z)] = -ELBO (we minimize this)
        total_loss = self.beta * kl_mean - recon_mean

        # Store the loss tensor so utils.train can differentiate it
        self.vae_loss = total_loss

        return total_loss

    def train(self, x, optimizer):
        """
        Training method for VAE.
        Uses the train function from utils.py as specified in the project requirements.

        Arguments: x: Input data batch, optimizer: Optimizer instance

        Returns the loss which is the Training loss value (negative ELBO)
        """
        # As specified by the project handout, 
        # we're delegating the actual training step to the utils.train 
        # function. I wrapped it in a method of our `VAE` class to keep 
        # the interface clean for the training script.
        from utils import train as utils_train
        return utils_train(self, x, optimizer)

    def generate_from_prior(self, n):
        """
        Generate samples from the prior distribution p(z).
        For visualization, returns the mean (mu_x) without noise.

        Arguments: n: Number of samples to generate

        Returns Generated images, shape (n, ...)
        """
        z = tf.random.normal(shape=(n, self.latent_dim))
        
        # Another polymorphic call. Python knows this should execute the Decoder.call method.
        mu_x = self.decoder(z, training=False)
        return mu_x

    def generate_from_posterior(self, x_batch):
        """
        Generate samples from the posterior q(z|x).
        For visualization, returns the mean reconstruction.

        Arguments: x_batch: Input batch of images

        Returns the reconstructed images (posterior mean)
        """
        # again, polymorphic calls to the Encoder.call and Decoder.call methods.
        mu, log_var = self.encoder(x_batch, training=False)
        z = mu  # use mean of posterior for visualization
        mu_x = self.decoder(z, training=False)
        return mu_x