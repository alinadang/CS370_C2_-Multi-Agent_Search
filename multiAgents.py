# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        score = successorGameState.getScore()

        if action == Directions.STOP: # do not stop
            score -= 5

        fList = newFood.asList()
        if fList:
            closestfood = min(manhattanDistance(newPos, food) for food in fList)
            score += 10.0 / (closestfood + 1) #closer food, larger reward
        score -= 2 * len(fList) #deduct points for remaining food (encourages eating)

        score -= 15 * len(successorGameState.getCapsules()) #encourage eating capsules

        for ghostState in newGhostStates: # Ghost heuristics
            ghostPos = ghostState.getPosition()
            dist = manhattanDistance(newPos, ghostPos)

            if ghostState.scaredTimer > 0:
                score += 5.0 / (dist + 1) #award approaching scared ghosts
            else: #ghost not scared
                if dist <= 1: #near ghost
                    return -9999 #bad
                score -= 2.0 / dist

        return score


def scoreEvaluationFunction(currentGameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        numAgents = gameState.getNumAgents()

        def minimax(state, agentIndex, depth):
            if state.isWin() or state.isLose() or depth == self.depth: # Stop 
                return self.evaluationFunction(state)

            # Pacman (maximizer)
            if agentIndex == 0:
                value = -float('inf')
                for action in state.getLegalActions(0):
                    successor = state.generateSuccessor(0, action)
                    value = max(value, minimax(successor, 1, depth))
                return value

            # Ghosts (minimizers)
            else:
                value = float('inf')
                nextAgent = agentIndex + 1

                for action in state.getLegalActions(agentIndex):
                    successor = state.generateSuccessor(agentIndex, action)

                    # If last ghost, go to next depth
                    if nextAgent == numAgents:
                        value = min(value, minimax(successor, 0, depth + 1))
                    else:
                        value = min(value, minimax(successor, nextAgent, depth))

                return value

        # Initial call from root
        bestScore = -float('inf')
        bestAction = None

        for action in gameState.getLegalActions(0):
            successor = gameState.generateSuccessor(0, action)
            score = minimax(successor, 1, 0)
            if score > bestScore:
                bestScore = score
                bestAction = action

        return bestAction


class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        numAgents = gameState.getNumAgents()
        def alphabeta(state, agentIndex, depth, alpha, beta):
            # Terminal
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state)

            nextAgent = agentIndex + 1

            # Pacman (maximizer)
            if agentIndex == 0:
                value = -float('inf')
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    val = alphabeta(successor, 1, depth, alpha, beta)
                    if val > value:
                        value = val
                    # alpha-beta prune: if value > beta, prune siblings
                    if value > beta:
                        return value
                    if value > alpha:
                        alpha = value
                return value

            # Ghosts (minimizers)
            else:
                value = float('inf')
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    # If last ghost, go to next depth
                    if nextAgent == numAgents:
                        val = alphabeta(successor, 0, depth + 1, alpha, beta)
                    else:
                        val = alphabeta(successor, nextAgent, depth, alpha, beta)
                    if val < value:
                        value = val
                    # alpha-beta prune: if value < alpha, prune remaining siblings
                    if value < alpha:
                        return value
                    if value < beta:
                        beta = value
                return value

        # Best action at root using alpha-beta
        bestAction = None
        bestScore = -float('inf')
        alpha = -float('inf')
        beta = float('inf')

        for action in gameState.getLegalActions(0):
            successor = gameState.generateSuccessor(0, action)
            val = alphabeta(successor, 1, 0, alpha, beta)
            if val > bestScore:
                bestScore = val
                bestAction = action
            if bestScore > alpha:
                alpha = bestScore

        return bestAction

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        numAgents = gameState.getNumAgents()

        def expectimax(state, agentIndex, depth):
            # Terminal
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)

            legalActions = state.getLegalActions(agentIndex)
            if not legalActions:
                return self.evaluationFunction(state)

            nextAgent = agentIndex + 1

            # Pacman (maximizer)
            if agentIndex == 0:
                bestVal = -float('inf')
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    val = expectimax(successor, 1, depth)
                    if val > bestVal:
                        bestVal = val
                return bestVal

            # Ghosts (expectation/chance)
            else:
                total = 0.0
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    if nextAgent == numAgents:
                        val = expectimax(successor, 0, depth + 1)
                    else:
                        val = expectimax(successor, nextAgent, depth)
                    total += val
                return total / len(legalActions)

        # max expected val @ root
        bestAction = None
        bestScore = -float('inf')
        for action in gameState.getLegalActions(0):
            successor = gameState.generateSuccessor(0, action)
            val = expectimax(successor, 1, 0)
            if val > bestScore:
                bestScore = val
                bestAction = action

        return bestAction

def betterEvaluationFunction(currentGameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    "*** YOUR CODE HERE ***"
    pacmanPos = currentGameState.getPacmanPosition()
    foodList = currentGameState.getFood().asList()
    capsuleList = currentGameState.getCapsules()
    ghostStates = currentGameState.getGhostStates()
    scaredT = [g.scaredTimer for g in ghostStates]

    score = currentGameState.getScore()

    # closer food better
    if foodList:
        d = [manhattanDistance(pacmanPos, f) for f in foodList]
        minFoodDist = min(d)
        foodDistScore = 1.0 / (minFoodDist + 1)
    else:
        foodDistScore = 10.0

    foodCountScore = -1.5 * len(foodList)  # neg points for food remaining
    capsuleScore = -3.0 * len(capsuleList)

    # Ghosts
    ghostScore = 0.0
    for g in ghostStates:
        gPos = g.getPosition()
        dist = manhattanDistance(pacmanPos, gPos)
        scared = g.scaredTimer

        if scared > 0:
            ghostScore += 2.0 / (dist + 1)
        else:
            if dist <= 1:
                return -999999.0
            ghostScore -= 2.0 / (dist)

    evaluation = score \
                 + 8.0 * foodDistScore \
                 + foodCountScore \
                 + capsuleScore \
                 + 4.0 * ghostScore

    return evaluation

# Abbreviation
better = betterEvaluationFunction
