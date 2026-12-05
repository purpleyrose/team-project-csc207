package trainer;

import entities.Corpus;
import entities.CharTokenizer;
import entities.Model;
import entities.ModelFactory;
import model.BasicModelConfig;
import model.BigramModel;
import torch.autograd.Variable;
import torch.optim.AdamW;
import torch.optim.Optimizer;
import use_case.train_model.ModelTrainer;
import use_case.train_model.TrainModelInputData;
import use_case.train_model.TrainingListener;

import java.util.function.Consumer;

/**
 * Trains a {@link BigramModel} on the corpus text.
 *
 * <p>Each step samples a batch of random windows, computes the cross-entropy of
 * the model's next-token predictions, backpropagates, and lets AdamW update the
 * weights. Only the context length, batch size, step count, seed and learning
 * rate are used; the layer, head and embedding settings are for the transformer.</p>
 *
 * <p>Training stops early, keeping the thread's interrupt flag, when the thread
 * is interrupted. That is how the Stop button works.</p>
 */
public class BigramTrainer implements ModelTrainer {

    /** Builds the model from its settings. */
    private final ModelFactory factory;
    /** Receives each trained model, so it can become the active model. */
    private final Consumer<Model> onTrained;

    /**
     * Creates a trainer that does not hand the trained model on.
     *
     * @param factory builds the model
     */
    public BigramTrainer(ModelFactory factory) {
        this(factory, model -> { });
    }

    /**
     * Creates a trainer.
     *
     * @param factory   builds the model
     * @param onTrained receives the model when training ends, including when it is stopped early
     */
    public BigramTrainer(ModelFactory factory, Consumer<Model> onTrained) {
        this.factory = factory;
        this.onTrained = onTrained;
    }

    @Override
    public float train(Corpus corpus, TrainModelInputData inputData, TrainingListener trainingListener) {
        String text = corpus.getFullText();
        CharTokenizer tokenizer = CharTokenizer.fromText(text);
        int[] data = tokenizer.encode(text);
        // A window plus its last target must fit in the text.
        int contextLength = Math.min(inputData.getContextLength(), data.length - 1);

        BasicModelConfig config = BasicModelConfig.bigram(tokenizer.tokens().size(), contextLength);
        BigramModel model = (BigramModel) factory.create(config, tokenizer, inputData.getSeed());
        Optimizer optimizer = new AdamW(model.trainableParameters(), inputData.getLearningRate(), 0f);
        BatchSampler sampler = new BatchSampler(data, inputData.getBatchSize(), contextLength, inputData.getSeed());

        int totalSteps = inputData.getTrainingSteps();
        float loss = Float.NaN;
        for (int step = 1; step <= totalSteps; step++) {
            if (Thread.currentThread().isInterrupted()) {
                break;
            }
            Batch batch = sampler.next();
            Variable logits = model.forward(batch.inputs());
            Variable lossVar = Variable.crossEntropy(logits, batch.targets());
            optimizer.zeroGrad();
            lossVar.backward();
            optimizer.step();
            loss = lossVar.item();
            trainingListener.onStep(step, totalSteps, loss);
        }
        onTrained.accept(model);
        return loss;
    }
}
