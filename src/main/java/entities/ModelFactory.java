package entities;

/**
 * Creates models using a configuration, tokenizer, and seed.
 */
public interface ModelFactory {

    /**
     * Creates a model with the supplied settings.
     *
     * @param config the model configuration
     * @param tokenizer the tokenizer used by the model
     * @param seed the seed used to initialize the model
     * @exception IllegalArgumentException if the architecture is not supported
     * @return the created model
     */
    Model create(ModelConfig config, Tokenizer tokenizer, long seed)
            throws IllegalArgumentException;
}

