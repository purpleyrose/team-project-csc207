package model;

import entities.Model;
import entities.ModelConfig;
import entities.ModelFactory;
import entities.Tokenizer;

/** Builds the model that matches a config's architecture: "bigram" or "transformer". */
public class DefaultModelFactory implements ModelFactory {

    @Override
    public Model create(ModelConfig config, Tokenizer tokenizer, long seed) {
        String architecture = config.getArchitecture();
        if ("bigram".equals(architecture)) {
            return new BigramModel(config, tokenizer, seed);
        }
        if ("transformer".equals(architecture)) {
            return new TransformerModel(config, tokenizer, seed);
        }
        throw new IllegalArgumentException("Unknown architecture '" + architecture + "'");
    }
}