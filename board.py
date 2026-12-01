import numpy as np
from helpers import Move
import random
from helpers import new_game
from constants import NUM_SIZES , BOARD_SIZE , INITIAL_RESERVE , SMALL , MEDIUM , LARGE , OBSTACLE

OPEN , ME , OPPONENT = 0,2,1 # DO NOT TOUCH



# PARAMETERS FOR MOVE ORDERING 

MOVE_SIZE_ORDERING_PLACEMENT = (LARGE,MEDIUM,SMALL) # moves from the reserve use these sizes in this order
MOVE_SIZE_ORDERING_BOARD_MOVE = (SMALL,MEDIUM,LARGE) # moves from a src -> dst privilegiate the sizes in this order

MOVE_ONTO_ORDERING_PLACEMENT = (OPPONENT , OPEN , ME )  # privilegiate moves from reserves to go onto 
MOVE_ONTO_ORDERING_BOARD_MOVE = (OPPONENT , OPEN , ME )  # privilegiate moves src->dst to go onto the cells occupied
PRIVILEGIATE_PLACEMENTS = True # privilegiate moves that move from the reserves onto the board

# its not a parameter but we also privilegiate the moves that are part of the most lines that can win, i.e cells in the same row or column or diagonal as block are part of 1 or 2 winning lines, while the others are part of 2 or 3 winning lines.

# END OF PARAMETERS FOR MOVE ORDERING

OBSTACLE_CODE = 63 # only 1's

PIECES_BIT = [[1 , 4, 16],[ 2 , 8 , 32]]

NUM_BITS_SIZE = 2
NUM_BITS_DST = 4
NUM_BITS_SRC = 5

SIZE_MASK = (1 << NUM_BITS_SIZE) - 1
DST_SHIFT = NUM_BITS_SIZE
DST_MASK = (1 << NUM_BITS_DST) - 1
SRC_SHIFT = NUM_BITS_SIZE + NUM_BITS_DST
PLACEMENT_SRC = 16

MoveTuple = tuple[int, int, int]

BOARD_LENGTH = BOARD_SIZE * BOARD_SIZE

ROW_WIN_MASK = 2**0 + 2**1 + 2**2 + 2**3

COLUMN_WIN_MASK = 2**0 + 2**4 + 2**8 + 2**12



MAIN_DIAGONAL = (0,5,10,15)
ANTI_DIAGONAL = (3 , 6, 9 , 12)


DIAGONAL_WIN_MASK = sum(2**i for i in  MAIN_DIAGONAL)
DIAGONAL_WIN_MASK2 = sum(2**i for i in  ANTI_DIAGONAL)

ROW_WINS = [ROW_WIN_MASK , ROW_WIN_MASK << 4 , ROW_WIN_MASK << 8 , ROW_WIN_MASK << 12]
COLUMN_WINS = [COLUMN_WIN_MASK , COLUMN_WIN_MASK << 1 , COLUMN_WIN_MASK << 2 , COLUMN_WIN_MASK << 3 ]
ALL_LINES = ROW_WINS + COLUMN_WINS + [DIAGONAL_WIN_MASK, DIAGONAL_WIN_MASK2]

ZOBRIST_LENGHT = 64
ZOBRIST_SEED = 1469598103934

CENTER, EDGE, CORNER = 0, 1, 2

CELL_TYPE = [
    CORNER, EDGE, EDGE, CORNER,
    CORNER, CENTER, EDGE, CORNER,
    EDGE,   EDGE,   EDGE,   EDGE,
    CORNER, EDGE,   EDGE,   CORNER
]



'''
Note:
This class uses a flat list for the board, so for all functions taking a cell index parameter, convert from 2D to 1D using 
 
cell = row * 4 + column

Board representation: 
each entry in the board is represented by an integer, thought we only care about the first 6 bits. the 6 bits represent the stack of the original numpy board.
For example, let's say one cell of the original numpy board is represented as [1 , 2 ,0]:
- player 1 has a small piece in the cell
- player 2 is covering that small piece with his own medium 
- nobody has a large piece 

then, the integer representing that cell will have the first 6 bits set as 001001, where each size is represented as 2 bits.
with the far right 2 bits being the large piece and the far left 2 bits being the small piece, and the middle 2 bits being the medium piece.

For each size, let's say the 2 bits have value x. 
If x==0, then nobody owns this size. 
If x ==1 (01), then player 1 owns this size. 
If x==2 (10), then player2 owns this size. 

So, let's do another example. given a cell 010110, we split the bits: 01 (large) 01(medium) 10(small)

So, we have that the small piece of player 2 is covered by the medium and large piece of player1.

Note that if a cell == 111111, then this cell is occupied by the block 

'''

'''
    format of move: \n
    bits 0-1: size. We only need 2 bits since size is s/m/l
    bits 2-5: dstCell. the index of the dst cell in the flat list. it uses 4 bits, so we can represent all 15 cells
    bits 6-10: srcCell. a value of 16 means its a move from the reserves (placement). it uses 5 bits, so we can represent all 15 cells, plus the value 16
'''
class board:
    
    
    def step(self , board: np.ndarray , reserves : np.ndarray , player: int)-> None: # called everytime we step()
        
        self._player = player - 1 # convert 1->0 , 2->1 
        self._board = [convert_entry(entry) for entry in board.reshape(16, NUM_SIZES).tolist()]
        self.reserves = reserves[1:].reshape(-1).tolist()
        
        self._compute_initial_hash()
        self._compute_initial_topPieces()
        self._compute_initial_topSizes()
        self._compute_initial_topMask()
        
    
    def __init__(self, board: np.ndarray) -> None: # the work here is done once
      
        
        self.blockPosition = np.flatnonzero(board[:, :, 0] == OBSTACLE)[0]
        self.block_row = self.blockPosition // BOARD_SIZE
        self.blockBit = 1 << self.blockPosition

        self.init_Zobrist()
    
        self.activeLines = tuple(line for line in ALL_LINES if (line & self.blockBit) ==0)
        
        self.Winning_Lines_Per_Cell = [self.getLinesForCell(cell_index) for cell_index in range(BOARD_LENGTH)] + [()] #last is for a placement
        self.cellOrder = sorted((c for c in range(BOARD_LENGTH) if c != self.blockPosition),
                                key=lambda c: -len(self.Winning_Lines_Per_Cell[c]))
        self.cellOrderReversed = self.cellOrder[::-1]
        
        
        self.hasSymmetry = False
        self.main_diagonal : bool
        
        if CELL_TYPE[self.blockPosition] != EDGE:
            self.hasSymmetry = True
            
            if self.blockPosition in MAIN_DIAGONAL:
                self.main_diagonal = True
                self.DIAGONAL_MAP = [((i & 3) << 2) | (i >> 2) for i in range(16)]
            else:
                self.DIAGONAL_MAP = [15 - ((i & 3) * 4 + (i >> 2)) for i in range(16)]
                
                
    
    def getLinesForCell(self, cell_index):
        cell_bit = 1 << cell_index
        return tuple(line for line in self.activeLines if line & cell_bit)
            
    '''
    self.topMask[0] = cells for which player0 small piece is on top
    self.topMask[1] = cells for which player1 small piece is on top
    self.topMask[2] = cells for which player0 medium piece is on top
    self.topMask[3] = cells for which player1 medium piece is on top
    self.topMask[4] = cells for which player0 large piece is on top
    self.topMask[5] = cells for which player1 large piece is on top
    '''
    
    def _compute_initial_topMask(self):
        self.topMask = [0] * 6 
        
        for cell_index, cell in enumerate(self._board):
            if cell == 0 or cell_index == self.blockPosition : continue
            self.topMask[cell.bit_length()-1] |= 1<< cell_index
    
    
    def _compute_initial_topPieces(self):
        self.topPieces = [0,0]
        
        for i , cell in enumerate(self._board):
            size = cell.bit_length()-1
            if size == -1 or i == self.blockPosition: continue
            
            self.topPieces[size % 2] |= (1 << i)
  
    def init_Zobrist(self):
        r = random.Random(ZOBRIST_SEED)
        # TODO: replace the numbers by the len of the board and reserves and number of bits of a cell
        self.zobristBoardHash = [[r.getrandbits(ZOBRIST_LENGHT) for _ in range(6)] for _ in range(BOARD_LENGTH)] # hash of the board
        self.zobristPlayerHash = r.getrandbits(ZOBRIST_LENGHT) # hash of which turn it is to play
        self.zobristReservesHash = [[r.getrandbits(ZOBRIST_LENGHT)  for _ in range(4)]for _ in range(6)] # hash of the reserves.

    
    def _compute_initial_hash(self):
        self.currentHash = 0
        self.symmetricHash = 0
        if self._player == 1:
            self.currentHash ^= self.zobristPlayerHash
    
        for i, numSize in enumerate(self.reserves):
            self.currentHash ^= self.zobristReservesHash[i][numSize]
            
        self.symmetricHash = self.currentHash # this does not change when the board gets reversed
        
        
        for cell_index , cell in enumerate(self._board):
            if cell_index == self.blockPosition: continue
            
            if self.hasSymmetry:
                index = self.DIAGONAL_MAP[cell_index]
                
            for i in range(cell.bit_length()): #guarranted to be less than 6,
                if cell & (1 << i) !=0: # check if bit is set.
                    self.currentHash ^= self.zobristBoardHash[cell_index][i]
                    
                    if self.hasSymmetry:
                        self.symmetricHash ^= self.zobristBoardHash[index][i]
    
    def _compute_initial_topSizes(self):
        self.topSizes = [0 for _ in range(16)]
        for index , cell in enumerate(self._board):
            if index == self.blockPosition:
                self.topSizes[index] = 3
                continue
            self.topSizes[index] =(cell.bit_length()-1) //2
               
    
    
    def execute_move(self, move: MoveTuple) ->int:
        '''applies the move and returns who won after making this move : 0= no one, 1 = player1 won, 2 = player2 won'''
        self._apply_move(move)
        return 1+ self._checkWinner(move)


    def undo_move(self, move: MoveTuple):
        self._apply_move(move, undo=True)


    def _apply_move(self, move: MoveTuple, undo: bool = False):
        size, dst, src = move

        mover = 1 - self._player if undo else self._player
        other_player = 1 - mover

        piece = PIECES_BIT[mover][size]

        if src == PLACEMENT_SRC:
            old_top = self._board[dst].bit_length() - 1
            if undo:
                self._board[dst] ^= piece
                self.reserves[mover * 3 + size] += 1
            else:
                self._board[dst] |= piece
                self.reserves[mover * 3 + size] -= 1

            dst_mask = 1 << dst
            self.topPieces[0] &= ~dst_mask
            self.topPieces[1] &= ~dst_mask

            new_top_from_cell = self._board[dst].bit_length() - 1
            self.topSizes[dst] = new_top_from_cell // 2 
            
            if old_top != -1:
                self.topMask[old_top] &= ~dst_mask
            if new_top_from_cell != -1:  
                self.topMask[new_top_from_cell] |= dst_mask
                

            if new_top_from_cell >= 0:
                self.topPieces[new_top_from_cell % 2] |= dst_mask

        else:
            from_cell = dst if undo else src
            to_cell = src if undo else dst
            
            old_to_top = self._board[to_cell].bit_length() - 1
            old_from_top = self._board[from_cell].bit_length() - 1

            self._board[from_cell] ^= piece
            self._board[to_cell] |= piece

            from_mask = 1 << from_cell
            to_mask = 1 << to_cell

            self.topPieces[0] &= ~from_mask
            self.topPieces[1] &= ~from_mask

            new_top_from_cell = self._board[from_cell].bit_length() - 1
            self.topSizes[from_cell] = new_top_from_cell // 2 # piece under it, or -1 if the cell is now empty
            self.topSizes[to_cell] = size

            if new_top_from_cell >= 0:
                self.topPieces[new_top_from_cell % 2] |= from_mask
                self.topMask[new_top_from_cell] |= from_mask # add the new size of the from size

            # remove the previous sizes
            if old_from_top != -1:
                self.topMask[old_from_top] &= ~from_mask
            if old_to_top != -1:
                self.topMask[old_to_top] &= ~to_mask
                
            self.topMask[size *2 + mover] |= to_mask
            
            self.topPieces[mover] |= to_mask
            self.topPieces[other_player] &= ~to_mask

        self.updateHash(size, dst, src , mover,undo)
        self._player = 1 - self._player
            
    def getTopPiece(self , cell : int)-> tuple [int , int]: 
        '''
        returns the size and who owns the top piece: (player , size)'''
        if cell ==self.blockPosition: return (0 , 3)
        most = self._board[cell].bit_length()-1
        if(most ==-1): return (0,0)
        return (1 + most % 2 , most //2 )

    def owned_by(self, cell : int): # between 0 1 2 or 3
        if cell ==self.blockPosition: return 3
        most = self._board[cell].bit_length()-1
        if most ==-1: return 0
        return 1 + most % 2
    
    def updateHash(self, size , dst , src , mover,undo = False):
    
        self.currentHash ^=self.zobristPlayerHash
        
        if src == PLACEMENT_SRC:
            newNumSize = mover *3 + size
                
            previousQuantityOffset = -1 if undo else 1
            self.currentHash ^= self.zobristReservesHash[newNumSize][self.reserves[newNumSize]]
            self.currentHash ^= self.zobristReservesHash[newNumSize][self.reserves[newNumSize] + previousQuantityOffset]
            
            if self.hasSymmetry:
                self.symmetricHash ^= self.zobristReservesHash[newNumSize][self.reserves[newNumSize]]
                self.symmetricHash ^= self.zobristReservesHash[newNumSize][self.reserves[newNumSize] + previousQuantityOffset]
                
        else:
            self.currentHash ^= self.zobristBoardHash[src][size*2 + mover]
            
            if self.hasSymmetry:
                
                self.symmetricHash ^= self.zobristBoardHash[self.DIAGONAL_MAP[src]][size*2 + mover]
                
        self.currentHash ^= self.zobristBoardHash[dst][size*2 + mover]
        if self.hasSymmetry:
            self.symmetricHash ^= self.zobristBoardHash[self.DIAGONAL_MAP[dst]][size*2 + mover]
    
    def _checkWinner(self, lastMove : MoveTuple)-> int:
        # we are checking SRC because moving a piece might have uncovered one under it at src.
        # dst comes first since the winning move is most likely on the destination tile
        linesPerCell = self.Winning_Lines_Per_Cell
        _, dst, src = lastMove
        lines = linesPerCell[dst] + linesPerCell[src]
        p = self._player
        for player in (p, 1 - p): # start with the player whose turn it is to play, because of rule 26
            playerTopPieces = self.topPieces[player]
            for line in lines:
                if playerTopPieces & line == line:
                    return player
        return -1
    
    def check_move_validity(self, move: MoveTuple):
        size , dst , src = move
        
        if size <0 or size > 2 or dst < 0 or dst > 15 or src < 0 or src > PLACEMENT_SRC or src == dst: return False # incorrect values
        
        if src == self.blockPosition or dst == self.blockPosition: return False # moving onto, or from the block position
        
        if src == PLACEMENT_SRC: 
            if self.reserves[self._player * 3 + size] == 0: return False # no more pieces of that size in the reserves
            
        else:
            topPiece = (self._board[src].bit_length() -1)
            trueSize=  topPiece // 2
            if trueSize!= size or topPiece % 2 != self._player: return False # the case where the src is empty is covered, source: trust me bro
        
        dstSize =  (self._board[dst].bit_length() -1)  //2
        
        # size from the move and the src size must be the same, and also must check if the player owns 
        return size > dstSize # src being empty is also englobed in this
    
    def highest_reserve_size(self, player)-> int:
        for size in (2,1,0):
            if self.reserves[player*3 + size]:
                return size
        return -1 
    

    def get_valid_moves(self):
        
        
        moves = self.getPreventingMoves()
        if moves:
            return moves
        
        
        me = self._player
        top = self.topSizes
        board = self._board
        
        
        # cells for which each size can be put on.
        cells = self.cellOrder
        targets = ([c for c in cells if top[c] < 0],
                   [c for c in cells if top[c] < 1],
                   [c for c in cells if top[c] < 2])

        # placements from the reserves
        placements = ([], [], [])
        base = me * 3
        for size in MOVE_SIZE_ORDERING_PLACEMENT:
            if self.reserves[base + size]:
                for dst in targets[size]:
                    topBit = board[dst].bit_length() - 1 # -1 = empty,
                    placements[OPEN if topBit < 0 else (ME if topBit & 1 == me else OPPONENT)].append((size, dst, PLACEMENT_SRC))

        # moves that are not placements
        sources = ([], [], [])
        own = self.topPieces[me]
        for src in self.cellOrderReversed:
            if own >> src & 1: # check if own that cell 
                sources[top[src]].append(src)

        boardMoves = ([], [], [])
        for size in MOVE_SIZE_ORDERING_BOARD_MOVE:
            for src in sources[size]:
                for dst in targets[size]:
                    topBit = board[dst].bit_length() - 1
                    boardMoves[OPEN if topBit < 0 else (ME if topBit & 1 == me else OPPONENT)].append((size, dst, src))

        p0, p1, p2 = MOVE_ONTO_ORDERING_PLACEMENT
        b0, b1, b2 = MOVE_ONTO_ORDERING_BOARD_MOVE
        placementMoves = placements[p0] + placements[p1] + placements[p2]
        movesOnBoard = boardMoves[b0] + boardMoves[b1] + boardMoves[b2]
        if PRIVILEGIATE_PLACEMENTS:
            return placementMoves + movesOnBoard
        return movesOnBoard + placementMoves
    
    
    def getPreventingMoves(self):
        # TODO: get moves that will prevent the opponent from winning immediately
        # will also return the moves in order
        return []
   
    def can_win_now(self):
        # TODO: returns the move to win now, or None if there is no opportunity to win immediately
        pass

def MoveTuple_to_int(move: MoveTuple) -> int:
    size, dst, src = move
    return size | (dst << DST_SHIFT) | (src << SRC_SHIFT)

def int_to_MoveTuple(move: int)-> MoveTuple:
    size = move & SIZE_MASK
    dst  = (move >> DST_SHIFT) & DST_MASK
    src = move >> SRC_SHIFT
    return (size, dst, src)
    
def move_to_Move_class(move : MoveTuple)-> Move:
    size , dst, src = move
    dstRow, dstColumn = int(dst /4) , dst % 4
    src = None if src == PLACEMENT_SRC else (int(src /4) , src % 4)
    return Move(src , (dstRow , dstColumn) , size)

def Move_to_MoveTuple(move : Move)-> MoveTuple:
    return (move.size , move.dest[0] *4 + move.dest[1], PLACEMENT_SRC if move.src is None else move.src[0] *4 + move.src[1])

def convert_entry(entry: np.ndarray) -> int:
    representation = 0

    for i, player in enumerate(entry):
        if player == 0:
            continue

        if player == 3:
            return OBSTACLE_CODE

        player -= 1
        representation |= PIECES_BIT[player][i]

    return representation
def print_move(move: MoveTuple):
    size , dst , src = move
    print(f'Size: {size}, dst: {dst}, src: {src}')

  
  
if __name__ == "__main__": 
    (np_board, reserves, obstacle, removed_size) = new_game(random.randrange(0,10000)) #(board, reserves, obstacle, removed_size)
    my_board = board(np_board)
    my_board.step(np_board , reserves , 1)

    initHash = my_board.currentHash


    print(f'block position: {my_board.blockPosition} is on diagonal: {my_board.hasSymmetry} \nstarting player: {my_board._player}\nreserves: {my_board.reserves}')


    first = (1 , 1 ,PLACEMENT_SRC)
    second = ( 2 , 4 ,PLACEMENT_SRC)
    third = (1 ,  12 , 1)
    fourth = (2 ,  14 , 4)
    fifth = (0,  3 , PLACEMENT_SRC)
    moves = [first, second, third ,fourth,fifth]

    symmetricStack = [my_board.symmetricHash]
    stack = [my_board.currentHash]

    for move in moves:
        if not my_board.check_move_validity(move):
            print("there is an illegal move : " + str(moves.index(move)))
            exit()
        my_board.execute_move(move)
        stack.append(my_board.currentHash)
        symmetricStack.append(my_board.symmetricHash)
        
        
    for move in reversed(moves):
        print(f'currentHashValid: {my_board.currentHash == stack.pop()} symmetricHash valid: {my_board.symmetricHash == symmetricStack.pop()}')
        my_board.undo_move(move)
    print(f'currentHashValid: {my_board.currentHash == stack.pop()} symmetricHash valid: {my_board.symmetricHash == symmetricStack.pop()}')







