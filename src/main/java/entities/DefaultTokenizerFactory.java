package entities;

import java.util.List;

/** Rebuilds the tokenizer that matches a saved tokenizer type. */
public class DefaultTokenizerFactory implements TokenizerFactory {

    @Override
    public Tokenizer create(String type, List<String> tokens, List<int[]> merges) {
        if ("char".equals(type)) {
            return new CharTokenizer(tokens);
        }
        throw new IllegalArgumentException("Unsupported tokenizer type '" + type + "'");
    }
}
