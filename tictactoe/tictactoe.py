"""
Tic Tac Toe Player
"""

import math
import copy

X = "X"
O = "O"
EMPTY = None

class InvalidInput(Exception):
    """Exception raised for invalid inputs."""
    pass

def initial_state():
    """
    Returns starting state of the board.
    """
    return [[EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY]]


def player(board):
    """
    Returns player who has the next turn on a board.
    """
    num_x = 0
    num_o = 0

    for row in board:
        for col in row:
            if col == X:
                num_x += 1
            elif col == O:
                num_o += 1

    if num_x > num_o:
        return O
    else:
        return X


def actions(board):
    """
    Returns set of all possible actions (i, j) available on the board.
    """
    action = set()

    for row in range(3):
        for col in range(3):
            if board[row][col] == 'X' or board[row][col] == 'O':
                continue
            else:
                action.add((row, col))

    return action


def result(board, action):
    """
    Returns the board that results from making move (i, j) on the board.
    """
    row, col = action

    if (row > 2 or row < 0) or (col > 2 or col < 0):
        raise Exception

    new_board = copy.deepcopy(board)

    if not new_board[row][col]:
        new_board[row][col] = player(board)
        return new_board
    else:
        raise Exception


def winner(board):
    """
    Returns the winner of the game, if there is one.
    """
    for row in range(3):
        for col in range(3):
            player = board[row][col]

            if player is None:
                continue

            # Check vertical
            if row == 0 and board[row + 1][col] == player and board[row + 2][col] == player:
                return player

            # Check horizontal
            if col == 0 and board[row][col + 1] == player and board[row][col + 2] == player:
                return player

            # Check diagnol (Top-left to bottom-right)
            if col == 0 and row == 0 and board[row + 1][col + 1] == player and board[row + 2][col + 2] == player:
                return player

            # Check anti-diagnol (Top-right to bottom-left)
            if col == 2 and row == 0 and board[row + 1][col - 1] == player and board[row + 2][col - 2] == player:
                return player

    return None


def terminal(board):
    """
    Returns True if game is over, False otherwise.
    """
    if winner(board):
        return True

    for row in range(3):
        for col in range(3):
            if not board[row][col]:
                return False

    return True


def utility(board):
    """
    Returns 1 if X has won the game, -1 if O has won, 0 otherwise.
    """
    win = winner(board)

    if win == X:
        return 1
    elif win == O:
        return -1
    else:
        return 0


def max_val(board):
    if terminal(board):
        return utility(board)

    v = -math.inf

    for action in actions(board):
        v = max(v, min_val(result(board, action)))

    return v

def min_val(board):
    if terminal(board):
        return utility(board)

    v = math.inf

    for action in actions(board):
        v = min(v, max_val(result(board, action)))

    return v


def minimax(board):
    """
    Returns the optimal action for the current player on the board.
    """
    if terminal(board):
        return None

    p = player(board)

    if p == X:
        optimal = max_val(board)
        for action in actions(board):
            if min_val(result(board, action)) == optimal:
                return action
    else:
        optimal = min_val(board)
        for action in actions(board):
            if max_val(result(board, action)) == optimal:
                return action
