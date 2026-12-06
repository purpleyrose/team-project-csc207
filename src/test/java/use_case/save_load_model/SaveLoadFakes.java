package use_case.save_load_model;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;

import entities.Model;
import entities.ModelConfig;
import entities.Tokenizer;
import torch.Tensor;

/** In-memory stand-ins shared by the Save and Load Model interactor tests. */
final class SaveLoadFakes {

    /** Not instantiable. */
    private SaveLoadFakes() {
    }

    /** Holds the active model in a field. */
    static final class FakeActiveModel implements ActiveModelAccess {
        Model model;

        @Override
        public Optional<Model> currentModel() {
            return Optional.ofNullable(model);
        }

        @Override
        public void setCurrentModel(Model model) {
            this.model = model;
        }
    }

    /** What a {@link FakeWeights} call does. */
    @FunctionalInterface
    interface Behaviour {
        Model run(String path, Model model) throws IOException, InvalidWeightFileException;
    }

    /** Records each call and delegates to a behaviour supplied by the test. */
    static final class FakeWeights implements ModelWeightsDataAccessInterface {
        final List<String> calls = new ArrayList<>();
        Behaviour behaviour = (path, model) -> model;

        @Override
        public void save(String path, Model model) throws IOException {
            calls.add("save " + path);
            try {
                behaviour.run(path, model);
            } catch (InvalidWeightFileException error) {
                throw new AssertionError("save never throws InvalidWeightFileException", error);
            }
        }

        @Override
        public Model load(String path) throws IOException, InvalidWeightFileException {
            calls.add("load " + path);
            return behaviour.run(path, null);
        }
    }

    /** A model that only answers {@link #config()}; the interactors never touch its weights. */
    static final class FakeModel implements Model {
        private final ModelConfig config;

        FakeModel(String architecture, int vocabSize, int contextLength) {
            this.config = new FakeConfig(architecture, vocabSize, contextLength);
        }

        @Override
        public LinkedHashMap<String, Tensor> parameters() {
            return new LinkedHashMap<>();
        }

        @Override
        public ModelConfig config() {
            return config;
        }

        @Override
        public Tokenizer tokenizer() {
            throw new UnsupportedOperationException();
        }

        @Override
        public void loadParameters(Map<String, Tensor> parameters) {
            throw new UnsupportedOperationException();
        }
    }

    /** Fixed sizes for {@link FakeModel}. */
    private record FakeConfig(String architecture, int vocabSize, int contextLength) implements ModelConfig {
        @Override
        public int getVocabSize() {
            return vocabSize;
        }

        @Override
        public int getContextLength() {
            return contextLength;
        }

        @Override
        public int getDModel() {
            return 0;
        }

        @Override
        public int getNLayers() {
            return 0;
        }

        @Override
        public int getNHeads() {
            return 0;
        }

        @Override
        public int getDFf() {
            return 0;
        }

        @Override
        public OptionalDouble getLearningRate() {
            return OptionalDouble.empty();
        }

        @Override
        public OptionalInt getTrainSteps() {
            return OptionalInt.empty();
        }

        @Override
        public OptionalDouble getFinalLoss() {
            return OptionalDouble.empty();
        }

        @Override
        public Optional<String> getCorpusName() {
            return Optional.empty();
        }

        @Override
        public String getArchitecture() {
            return architecture;
        }
    }
}
