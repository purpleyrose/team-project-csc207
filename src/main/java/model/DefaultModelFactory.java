package model;

import entities.Model;
import entities.ModelConfig;
import entities.ModelFactory;
import entities.Tokenizer;

/** Builds the model that matches a config's architecture. */
public class DefaultModelFactory implements ModelFactory {

    @Override
    public Model create(ModelConfig config, Tokenizer tokenizer, long seed) {
        String architecture = config.getArchitecture();
        if ("bigram".equals(architecture)) {
            return new BigramModel(config, tokenizer, seed);
        }
        throw new IllegalArgumentException("Unknown architecture '" + architecture + "'");
    }
}
