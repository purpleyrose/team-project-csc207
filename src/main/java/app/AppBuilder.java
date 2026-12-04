package app;

import data_access.InMemoryCorpusStore;
import interface_adapter.train_model.TrainModelController;
import interface_adapter.train_model.TrainModelPresenter;
import interface_adapter.train_model.TrainingViewModel;
import trainer.FakeModelTrainer;
import use_case.train_model.ModelTrainer;
import use_case.train_model.TrainModelDataAccessInterface;
import use_case.train_model.TrainModelInteractor;
import use_case.train_model.TrainModelOutputBoundary;
import view.Theme;
import view.TrainingView;
import data_access.LocalCorpusFileReader;
import interface_adapter.load_corpus.LoadCorpusController;
import interface_adapter.load_corpus.LoadCorpusPresenter;
import interface_adapter.load_corpus.LoadCorpusViewModel;
import use_case.load_corpus.LoadCorpusInteractor;
import view.LoadCorpusPanel;

//Generate Text
import interface_adapter.generate_text.GenerateTextController;
import interface_adapter.generate_text.GenerateTextPresenter;
import interface_adapter.generate_text.GenerateTextViewModel;
import use_case.generate_text.GenerateTextDataAccessInterface;
import use_case.generate_text.GenerateTextInteractor;
import use_case.generate_text.GenerateTextOutputBoundary;
import use_case.generate_text.TemperatureTokenSampler;
import view.GenerateTextView;

import javax.swing.JFrame;
import javax.swing.JPanel;
import java.awt.CardLayout;
import java.awt.Dimension;
import javax.swing.ButtonGroup;
import javax.swing.JToggleButton;
import java.awt.BorderLayout;
import java.awt.FlowLayout;

/**
 * Builds the application one view and one use case at a time. Each use case
 * owner adds an {@code addXView()} and {@code addXUseCase()} pair here, and
 * {@link Main} chains the calls.
 *
 * <p>Add a view before its use case: the use case connects its controller to
 * the view.</p>
 */
public class AppBuilder {

    /** Milliseconds the fake trainer waits between steps, so runs are visible. */
    private static final long FAKE_STEP_DELAY_MS = 2;

    /** Holds every view; one is shown at a time. */
    private final CardLayout cardLayout = new CardLayout();
    /** The panel that the views are added to. */
    private final JPanel cardPanel = new JPanel(cardLayout);

    /** Where Train Model reads the corpus from. */
    private final InMemoryCorpusStore corpusStore = new InMemoryCorpusStore();
    /** The trainer Train Model uses. Swap in the real trainer here. */
    private final ModelTrainer modelTrainer = new FakeModelTrainer(FAKE_STEP_DELAY_MS);

    /** The training view model, created by {@link #addTrainingView()}. */
    private TrainingViewModel trainingViewModel;
    /** The training view, created by {@link #addTrainingView()}. */
    private TrainingView trainingView;

    /** The Generate Text view model, created by {@link #addGenerateTextView()}. */
    private GenerateTextViewModel generateTextViewModel;
    /** The Generate Text view, created by {@link #addGenerateTextView()}. */
    private GenerateTextView generateTextView;
    /** The Load Corpus Panel, created by{@link #addLoadCorpus()}. */
    private LoadCorpusPanel loadCorpusPanel;

    /** Creates an empty builder. */
    public AppBuilder() {
        cardPanel.setBackground(Theme.BACKGROUND);
    }

    /**
     * Adds the Train Model screen.
     *
     * @return this builder
     */
    public AppBuilder addTrainingView() {
        trainingViewModel = new TrainingViewModel();
        trainingView = new TrainingView(trainingViewModel);
        cardPanel.add(trainingView, trainingView.getViewName());
        return this;
    }

    /**
     * Adds the Generate Text screen.
     *
     * @return this builder
     */
    public AppBuilder addGenerateTextView() {
        generateTextViewModel = new GenerateTextViewModel();
        generateTextView = new GenerateTextView(generateTextViewModel);
        cardPanel.add(generateTextView, generateTextView.getViewName());
        return this;
    }

    /**
     * Adds the Train Model use case and connects it to the training view.
     *
     * @return this builder
     * @throws IllegalStateException if {@link #addTrainingView()} has not been called
     */
    public AppBuilder addTrainModelUseCase() {
        if (trainingView == null) {
            throw new IllegalStateException("Call addTrainingView() before addTrainModelUseCase()");
        }
        TrainModelOutputBoundary presenter = new TrainModelPresenter(trainingViewModel);
        TrainModelInteractor interactor = new TrainModelInteractor(corpusStore, presenter, modelTrainer);
        trainingView.setTrainModelController(new TrainModelController(interactor));
        return this;
    }

    /**
     *Adds the Load Corpus screen and connects it to the shared corpus store.
     *
     * @return this builder
     */
    public AppBuilder addLoadCorpus(){
        LoadCorpusViewModel viewModel = new LoadCorpusViewModel();
        LoadCorpusPresenter presenter = new LoadCorpusPresenter(viewModel);
        LoadCorpusInteractor interactor = new LoadCorpusInteractor(new LocalCorpusFileReader(), corpusStore, presenter, 10);
        LoadCorpusController controller = new LoadCorpusController(interactor);

        loadCorpusPanel = new LoadCorpusPanel(controller, viewModel);
        cardPanel.add(loadCorpusPanel, "loadCorpus");
        return this;
    }

    /**
     * Adds the Generate Text use case and connects it to the Generate Text view.
     *
     * @param modelSource looks up the active model for each request and returns an empty
     *                    optional when no model is available
     * @return this builder
     * @throws IllegalStateException if {@link #addGenerateTextView()} has not been called
     */
    public AppBuilder addGenerateTextUseCase(GenerateTextDataAccessInterface modelSource) {
        if (generateTextView == null) {
            throw new IllegalStateException("Call addGenerateTextView() before addGenerateTextUseCase()");
        }
        GenerateTextOutputBoundary presenter = new GenerateTextPresenter(generateTextViewModel);
        GenerateTextInteractor interactor = new GenerateTextInteractor(
                modelSource, presenter, new TemperatureTokenSampler());
        generateTextView.setGenerateTextController(new GenerateTextController(interactor));
        return this;
    }

    /**
     * Creates the switch between the training and Generate Text views.
     *
     * @return the navigation panel
     */
    private JPanel buildNavigation() {
        JToggleButton train = new JToggleButton("Train", true);
        JToggleButton generate = new JToggleButton("Generate");
        ButtonGroup group = new ButtonGroup();
        group.add(train);
        group.add(generate);

        train.addActionListener(e -> cardLayout.show(cardPanel, trainingView.getViewName()));
        generate.addActionListener(e -> cardLayout.show(cardPanel, generateTextView.getViewName()));

        JPanel navigation = new JPanel(new FlowLayout(FlowLayout.LEADING, 12, 8));
        navigation.setBackground(Theme.BACKGROUND);
        navigation.add(train);
        navigation.add(generate);

        if(loadCorpusPanel != null){
            JToggleButton loadCorpus = new JToggleButton("Corpus");
            group.add(loadCorpus);
            loadCorpus.addActionListener(event -> cardLayout.show(cardPanel, "loadCorpus"));
            navigation.add(loadCorpus);
        }

        navigation.add(train);
        navigation.add(generate);
        return navigation;
    }

    /**
     * Creates the window, showing the training view first.
     *
     * @return the window, not yet visible
     */
    public JFrame build() {
        JFrame frame = new JFrame("Text Generation Studio");
        frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        JPanel root = new JPanel(new BorderLayout());
        if (trainingView != null && generateTextView != null) {
            root.add(buildNavigation(), BorderLayout.NORTH);
        }
        root.add(cardPanel, BorderLayout.CENTER);
        frame.setContentPane(root);
        frame.setMinimumSize(new Dimension(1000, 680));
        if (trainingView != null) {
            cardLayout.show(cardPanel, trainingView.getViewName());
        }
        frame.pack();
        frame.setLocationRelativeTo(null);
        return frame;
    }
}