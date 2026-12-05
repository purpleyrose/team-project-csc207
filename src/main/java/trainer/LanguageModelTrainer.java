package trainer;

import entities.CharTokenizer;
import entities.Corpus;
import entities.ModelFactory;
import model.BasicModelConfig;
import model.TrainableModel;
import torch.autograd.Variable;
import torch.optim.AdamW;
import torch.optim.Optimizer;
import use_case.train_model.ModelTrainer;
import use_case.train_model.TrainModelInputData;
import use_case.train_model.TrainingListener;

import java.util.Arrays;
import java.util.function.Consumer;

/**
 * Trains a character-level language model on the corpus text.
 *
 * <p>Each step samples a batch of random windows, computes the cross-entropy of the
 * model's next-token predictions for each window, averages them, backpropagates, and
 * lets AdamW update the weights. Windows go through the model one at a time, so
 * attention in one window can never see the tokens of another.</p>
 *
 * <p>Which model is trained is chosen when the trainer is created:
 * {@link #TRANSFORMER} uses every setting from the training form, and {@link #BIGRAM}
 * only uses the context length, batch size, step count, seed and learning rate.</p>
 *
 * <p>Training stops early, keeping the thread's interrupt flag, when the thread
 * is interrupted. That is how the Stop button works.</p>
 */
public class LanguageModelTrainer implements ModelTrainer {

    /** Architecture name of the transformer. */
    public static final String TRANSFORMER = "transformer";
    /** Architecture name of the bigram model. */
    public static final String BIGRAM = "bigram";
    /** Each block's feed-forward layer is this many times wider than the embedding. */
    private static final int FF_MULTIPLIER = 4;

    /** Builds the model from its settings. */
    private final ModelFactory factory;
    /** Which model to train: {@link #TRANSFORMER} or {@link #BIGRAM}. */
    private final String architecture;
    /** Receives each trained model, so it can become the active model. */
    private final Consumer<TrainableModel> onTrained;

    /**
     * Creates a trainer that does not hand the trained model on.
     *
     * @param factory      builds the model
     * @param architecture {@link #TRANSFORMER} or {@link #BIGRAM}
     * @throws IllegalArgumentException if the architecture is neither
     */
    public LanguageModelTrainer(ModelFactory factory, String architecture) {
        this(factory, architecture, model -> { });
    }

    /**
     * Creates a trainer.
     *
     * @param factory      builds the model
     * @param architecture {@link #TRANSFORMER} or {@link #BIGRAM}
     * @param onTrained    receives the model when training ends, including when it is stopped early
     * @throws IllegalArgumentException if the architecture is neither
     */
    public LanguageModelTrainer(ModelFactory factory, String architecture,
                                Consumer<TrainableModel> onTrained) {
        if (!TRANSFORMER.equals(architecture) && !BIGRAM.equals(architecture)) {
            throw new IllegalArgumentException("Unknown architecture '" + architecture + "'");
        }
        this.factory = factory;
        this.architecture = architecture;
        this.onTrained = onTrained;
    }

    @Override
    public float train(Corpus corpus, TrainModelInputData inputData, TrainingListener trainingListener) {
        String text = corpus.getFullText();
        CharTokenizer tokenizer = CharTokenizer.fromText(text);
        int[] data = tokenizer.encode(text);
        // A window plus its last target must fit in the text.
        int contextLength = Math.min(inputData.getContextLength(), data.length - 1);

        BasicModelConfig config = configFor(tokenizer.tokens().size(), contextLength, inputData);
        TrainableModel model = (TrainableModel) factory.create(config, tokenizer, inputData.getSeed());
        Optimizer optimizer = new AdamW(model.trainableParameters(), inputData.getLearningRate(), 0f);
        BatchSampler sampler = new BatchSampler(data, inputData.getBatchSize(), contextLength, inputData.getSeed());

        int totalSteps = inputData.getTrainingSteps();
        float loss = Float.NaN;
        for (int step = 1; step <= totalSteps; step++) {
            if (Thread.currentThread().isInterrupted()) {
                break;
            }
            Variable lossVar = batchLoss(model, sampler.next(), contextLength);
            optimizer.zeroGrad();
            lossVar.backward();
            optimizer.step();
            loss = lossVar.item();
            trainingListener.onStep(step, totalSteps, loss);
        }
        onTrained.accept(model);
        return loss;
    }

    /**
     * Builds the settings of the model to train.
     *
     * @param vocabSize     number of distinct tokens in the text
     * @param contextLength tokens per window
     * @param inputData     the training form's settings
     * @return the settings
     */
    private BasicModelConfig configFor(int vocabSize, int contextLength, TrainModelInputData inputData) {
        if (BIGRAM.equals(architecture)) {
            return BasicModelConfig.bigram(vocabSize, contextLength);
        }
        int dModel = inputData.getEmbeddingSize();
        return BasicModelConfig.transformer(vocabSize, contextLength, dModel,
                inputData.getLayers(), inputData.getHeads(), FF_MULTIPLIER * dModel);
    }

    /**
     * Computes the average loss over a batch, running each window through the model separately.
     *
     * @param model         the model being trained
     * @param batch         the windows, laid end to end
     * @param contextLength tokens per window
     * @return the mean cross-entropy over every window, shape {@code [1]}
     */
    static Variable batchLoss(TrainableModel model, Batch batch, int contextLength) {
        int[] inputs = batch.inputs();
        int[] targets = batch.targets();
        int windows = inputs.length / contextLength;
        Variable total = null;
        for (int w = 0; w < windows; w++) {
            int from = w * contextLength;
            int to = from + contextLength;
            Variable logits = model.forward(Arrays.copyOfRange(inputs, from, to));
            Variable windowLoss = Variable.crossEntropy(logits, Arrays.copyOfRange(targets, from, to));
            total = total == null ? windowLoss : total.add(windowLoss);
        }
        return total.mul(1f / windows);
    }
}