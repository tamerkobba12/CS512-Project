import time                 # provides timing for benchmarks
import numpy as np          # provides complex math and array functions
from scipy.stats import binom   # number of features per random row (see Create_A_Population)
from sklearn import svm     # provides Support Vector Regression
import csv
import os
import pandas as pd         # reads the output file again at the end (pickBestModel)

# Local files created by me
import mlr
import FromDataFileMLR
import FromFinessFileMLR

# ------------------------------------------------------------------------------
# The numbers from the BPSO slides, kept together so they are easy to find
NUM_ITERATIONS = 1000   # populations in total (the first one plus 999 new ones)
ALPHA_START = 0.5       # alpha starts at 0.5 ...
ALPHA_END = 0.33        # ... and goes down to 0.33 by the last iteration
C1 = 2                  # acceleration constant toward the local best matrix
C2 = 2                  # acceleration constant toward the global best row
INERTIA_WEIGHT = 0.9    # how much of the old velocity is kept
MIN_FEATURES = 5        # a random row has at least 5 features set to 1 ...
MAX_FEATURES = 15       # ... and at most 15
EPS = 0.015             # chance of each feature being set to 1 in a random row
# Two additions to the slides (see the README, "Where the code differs from the slides"):
MAX_VELOCITY = 1.0      # velocity is capped at 1 (without the cap it grows past 1 and the bit freezes)
RESTART_STUCK = True    # a row that did not change in a generation (or has no features) restarts
                        # at a new random row with new random velocity; its local best is kept
# ------------------------------------------------------------------------------

class BPSO:
    def __init__(self, numOfPop, numOfFea):
        # Acquires and formats data from Train, Validation, Test .csv files
        self.filedata = FromDataFileMLR.DataFromFile()
        # Performs data analysis on training, validation, and test data
        self.analyzer = FromFinessFileMLR.FitnessResults()
        self.NumIterations = NUM_ITERATIONS
        self.alpha = ALPHA_START  # starting alpha value
        self.GlobalBestRow = np.zeros(numOfFea, dtype=int)  # best-fitting row yet found
        self.GlobalBestFitness = 10000  # fitness of GlobalBestRow, initialized very high
        self.VelocityM = np.zeros((numOfPop, numOfFea))  # Velocity matrix
        self.LocalBestM = np.zeros((numOfPop, numOfFea), dtype=int)  # local best matrix
        self.LocalBestM_Fit = np.full(numOfPop, 10000.0)  # local best matrix fitnesses
    #------------------------------------------------------------------------------
    def getRand(self):
        return int.from_bytes(os.urandom(8), byteorder="big") / ((1 << 64) - 1)
    #------------------------------------------------------------------------------
    def CreateInitialVelocity(self, numOfPop, numOfFea):
        # Each element in initial VelocityMatrix is a random number between 0 and 1
        # (the whole 50 x numOfFea matrix at once instead of two nested loops)
        self.VelocityM = np.random.random((numOfPop, numOfFea))
    #------------------------------------------------------------------------------
    def Create_A_Population(self, numOfPop, numOfFea, eps=EPS):
        # Each row: every feature is 1 with chance eps (1.5%), and the row must have 5 to 15
        # features. The template draws a row again until the count is 5..15; that is the same as
        # drawing the count from the binomial(numOfFea, eps) chances limited to 5..15 and then
        # switching on that many features at random places, which is what this does for all
        # rows at once (no loops).
        counts = np.arange(MIN_FEATURES, MAX_FEATURES + 1)
        chances = binom.pmf(counts, numOfFea, eps)
        rowCounts = np.random.choice(counts, size=numOfPop, p=chances / chances.sum())
        # a random order of the columns in every row; the first rowCounts[i] places become 1
        ranks = np.random.random((numOfPop, numOfFea)).argsort(axis=1).argsort(axis=1)
        return (ranks < rowCounts[:, None]).astype(int)
    #------------------------------------------------------------------------------
    def getAValidrow(self, numOfFea, eps=EPS):
        # Returns one random row with 5 to 15 features (a population of one row)
        return self.Create_A_Population(1, numOfFea, eps)[0]
    #------------------------------------------------------------------------------
    # The following creates an output file. Every time a model is created the
    # descriptors of the model, the name of the model (ex: "MLR" for multiple
    # linear regression of "SVM" support vector machine) the R^2 of training, Q^2
    # of training,R^2 of validation, and R^2 of test is placed in the output file
    def createAnOutputFile(self):
        timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        file_name = "{}.csv".format(timestamp)
        self.fileOut = open(file_name, 'w', newline='')   # kept so main() can close it at the end
        self.fileName = file_name                          # kept so pickBestModel can read it again
        fileW = csv.writer(self.fileOut)

        fileW.writerow(['Descriptor ID', 'Fitness', 'Model','R2', 'Q2',
                'R2Pred_Validation', 'R2Pred_Test'])

        return fileW
    #-------------------------------------------------------------------------------------------
    def createANewPopulation(self, numOfPop, numOfFea, OldPopulation):
        # Update alpha (0.5 -> 0.33 over the iterations) and p = 0.5 * (1 + alpha)
        self.alpha = self.alpha - (ALPHA_START - ALPHA_END) / self.NumIterations
        p = 0.5 * (1 + self.alpha)

        # Every element at once, from the slides:
        #   velocity <= alpha       -> keep the old population value
        #   alpha < velocity <= p   -> take the local best matrix value
        #   p < velocity <= 1       -> take the global best row value
        #   otherwise (velocity > 1)-> keep the old population value
        V = self.VelocityM
        NewPopulation = np.select(
            [V <= self.alpha, V <= p, V <= 1],
            [OldPopulation, self.LocalBestM, np.broadcast_to(self.GlobalBestRow, V.shape)],
            default=OldPopulation)

        # ADDED: restart the rows that are stuck (did not change at all) or have no features.
        # Their local best row is kept, so they are still pulled back toward it.
        stuck = RESTART_STUCK & (((NewPopulation == OldPopulation).all(axis=1)) | (NewPopulation.sum(axis=1) == 0))
        NewPopulation = np.where(stuck[:, None], self.Create_A_Population(numOfPop, numOfFea), NewPopulation)
        self.VelocityM = np.where(stuck[:, None], np.random.random((numOfPop, numOfFea)), self.VelocityM)
        self.restarts = int(stuck.sum())

        popchanges = int((NewPopulation != OldPopulation).sum())   # how many bits changed
        return NewPopulation.copy(), popchanges
    #-------------------------------------------------------------------------------------------
    def FindGlobalBestRow(self):
        # The global best row is the row of the local best matrix with the best (lowest) fitness
        best = np.argmin(self.LocalBestM_Fit)
        self.GlobalBestRow = self.LocalBestM[best].copy()
        self.GlobalBestFitness = self.LocalBestM_Fit[best]
    #-------------------------------------------------------------------------------------------
    def UpdateLocalMatrix(self, NewPopulation, NewPopFitness):
        # For each row i: if the new row's fitness is better than local best row i, it replaces it
        better = NewPopFitness < self.LocalBestM_Fit
        self.LocalBestM = np.where(better[:, None], NewPopulation, self.LocalBestM)
        self.LocalBestM_Fit = np.where(better, NewPopFitness, self.LocalBestM_Fit)
    #-------------------------------------------------------------------------------------------
    def UpdateVelocityMatrix(self, NewPop, c1=C1, c2=C2, inertiaWeight=INERTIA_WEIGHT):
        # From the slides, for every [i][j] (one new random number per element):
        #   term1 = c1 * random() * (localBestMatrix[i][j] - population[i][j])
        #   term2 = c2 * random() * (globalBestRow[j] - population[i][j])
        #   velocity[i][j] = |inertiaWeight * velocity[i][j] + term1 + term2|
        # ADDED: the velocity is capped at MAX_VELOCITY (1). Returns the average velocity.
        term1 = c1 * np.random.random(NewPop.shape) * (self.LocalBestM - NewPop)
        term2 = c2 * np.random.random(NewPop.shape) * (self.GlobalBestRow - NewPop)
        self.VelocityM = np.minimum(np.abs(inertiaWeight * self.VelocityM + term1 + term2), MAX_VELOCITY)
        return self.VelocityM.mean()
    #-------------------------------------------------------------------------------------------
    def OneIteration(self, NumOfGenerations):
        # Steps 5-7 of the slides for one generation: new population, train it, update the
        # local best matrix, the global best row and the velocity matrix.
        OldPopulation = self.population.copy()
        self.population, popchanges = self.createANewPopulation(self.numOfPop, self.numOfFea, OldPopulation)
        fittingStatus, self.fitness = self.analyzer.validate_model(self.model, self.fileW, self.population,
                                *self.data)
        self.UpdateLocalMatrix(self.population, self.fitness)
        self.FindGlobalBestRow()
        avgV = self.UpdateVelocityMatrix(self.population)
        print("Generation", NumOfGenerations, "alpha", round(self.alpha, 4), "bits changed", popchanges, "restarts", self.restarts,
              "avg velocity", round(avgV, 4), "best fitness", round(self.GlobalBestFitness, 4))
        return self.GlobalBestFitness
    #-------------------------------------------------------------------------------------------
    def PerformOneThousndIterations(self, numOfPop, numOfFea, population, fitness, model, fileW,
                                   TrainX, TrainY, ValidateX, ValidateY, TestX, TestY):
        # Generations 2 .. NumIterations (generation 1 is the first population, made in main)
        self.numOfPop, self.numOfFea, self.model, self.fileW = numOfPop, numOfFea, model, fileW
        self.population, self.fitness = population, fitness
        self.data = (TrainX, TrainY, ValidateX, ValidateY, TestX, TestY)
        # the global best fitness after every generation (map runs OneIteration once per generation)
        return np.array(list(map(self.OneIteration, range(2, self.NumIterations + 1))))
    #-------------------------------------------------------------------------------------------
    def pickBestModel(self, title, R2req_train, Q2req_train, R2req_validate, R2req_test):
        # Reads the output file again and prints the best model: the lowest fitness among the
        # models whose R^2 of training, Q^2 of training, R^2 of validation and R^2 of test are
        # all at least the requirement (and below 1). Each model is counted once; on equal
        # fitness (2 decimals in the file), the one with the fewest descriptors is shown.
        table = pd.read_csv(self.fileName)
        scores = table[["R2", "Q2", "R2Pred_Validation", "R2Pred_Test"]]
        needed = [R2req_train, Q2req_train, R2req_validate, R2req_test]
        ok = ((scores >= needed).all(axis=1) & (scores < 1).all(axis=1))
        good = table[ok].drop_duplicates(subset="Descriptor ID")

        print()
        print(title)
        if good.empty:
            print("   no model meets these minimums ({} rows in the file)".format(len(table)))
            return None
        good = good.assign(NumDescriptors=good["Descriptor ID"].str.count(",") + 1)
        best = good[good["Fitness"] == good["Fitness"].min()].sort_values("NumDescriptors", kind="stable")
        row = best.iloc[0]
        print("   {} rows in the file, {} different models qualify".format(len(table), len(good)))
        print("   best fitness {} ({} models tied; the one with the fewest descriptors is shown)".format(row["Fitness"], len(best)))
        print("   descriptors ({}): {}".format(row["NumDescriptors"], row["Descriptor ID"]))
        print("   R2 train {}, Q2 {}, R2 validation {}, R2 test {}".format(
              row["R2"], row["Q2"], row["R2Pred_Validation"], row["R2Pred_Test"]))
        return row["Descriptor ID"]
#end of BPSO class

#--------------------------------------------------------------------------------------------
#Main program
def main():
    np.random.seed(42)    # same seed -> same results every run (remove for a different run each time)
    numOfPop = 50

    # create an object of Multiple Linear Regression model.
    # The class is located in mlr file
    model = mlr.MLR()
    filedata = FromDataFileMLR.DataFromFile()

    # Final model requirements (the slides: all four >= 0.5 and < 1). As in Project 1 we
    # first ask for 0.6 on all four and fall back to the slides' 0.5 if no model reaches it.
    R2req_train    = .6
    Q2req_train    = .6
    R2req_validate = .6
    R2req_test     = .6

    # getAllOfTheData is in FromDataFileMLR file. The following places the data
    # (training data, validation data, and test data) into associated matrices.
    # Rescaling is already done in preprocessing.py, so rescaleTheData is not called.
    TrainX, TrainY, ValidateX, ValidateY, TestX, TestY = filedata.getAllOfTheData()
    numOfFea = TrainX.shape[1]      # the number of columns (features) in the data files

    dataminer = BPSO(numOfPop, numOfFea)
    # create an output file. Name the object to be FileW
    fileW = dataminer.createAnOutputFile()

    # Step 1: initial population (made randomly, as in the GA) and train it
    population = dataminer.Create_A_Population(numOfPop, numOfFea)
    fittingStatus, fitness = dataminer.analyzer.validate_model(model, fileW, population,
        TrainX, TrainY, ValidateX, ValidateY, TestX, TestY)

    # Step 2: initial velocity matrix (random numbers between 0 and 1)
    dataminer.CreateInitialVelocity(numOfPop, numOfFea)
    # Step 3: the local best matrix starts as the initial population, with its fitness
    dataminer.LocalBestM = population.copy()
    dataminer.LocalBestM_Fit = fitness.copy()
    # Step 4: the global best row is the row of the local best matrix with the best fitness
    dataminer.FindGlobalBestRow()

    # Steps 5-7, repeated until 1000 populations have been trained
    dataminer.PerformOneThousndIterations(numOfPop, numOfFea, population, fitness, model, fileW,
                               TrainX, TrainY, ValidateX, ValidateY, TestX, TestY)

    dataminer.fileOut.close()
    print("Done. Every model that was scored is in the file", dataminer.fileName)

    # the final model: the lowest fitness among the models that meet the requirements above
    best = dataminer.pickBestModel("Best model (lowest fitness) with R2 train >= {}, Q2 >= {}, R2 validation >= {}, R2 test >= {}:".format(
                                   R2req_train, Q2req_train, R2req_validate, R2req_test),
                                   R2req_train, Q2req_train, R2req_validate, R2req_test)
    if best is None:        # nothing reaches that: use the slides' bar, all four at least 0.5
        dataminer.pickBestModel("Best model (lowest fitness) with all four at least 0.5 (the slides):", .5, .5, .5, .5)
#main routine ends in here
#------------------------------------------------------------------------------
main()
#------------------------------------------------------------------------------
