import numpy as np
from helpers import Move
import random

from helpers import new_game
from constants import NUM_SIZES , BOARD_SIZE , INITIAL_RESERVE

OBSTACLE_CODE = 63 # only 1's

PIECES_BIT = [[1 , 4, 16],[ 2 , 8 , 32]]

#TODO add them to the operations on moves above for clarity
NUM_BITS_SIZE = 2
NUM_BITS_DST = 4
NUM_BITS_SRC = 6


IMPOSSIBLE_MASK = 1 << 16
ROW_WIN_MASK = 2**0 + 2**1 + 2**2 + 2**3

COLUMN_WIN_MASK = 2**0 + 2**4 + 2**8 + 2**12

DIAGONAL_WIN_MASK = 2**0 + 2**5 + 2**10 + 2**15
DIAGONAL_WIN_MASK2 = 2**3 + 2**6 + 2**9 + 2**12

ROW_WINS = [ROW_WIN_MASK , ROW_WIN_MASK << 4 , ROW_WIN_MASK << 8 , ROW_WIN_MASK << 12]
COLUMN_WINS = [COLUMN_WIN_MASK , COLUMN_WIN_MASK << 1 , COLUMN_WIN_MASK << 2 , COLUMN_WIN_MASK << 3 ]

ZOBRIST_LENGHT = 64
ZOBRIST_SEED = 1469598103934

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
    def __init__(self, board: np.ndarray, reserves: np.ndarray, player: int) -> None:
        self._player = player - 1 # convert 1->0 , 2->1 
        self._board = [convert_entry(entry) for entry in board.reshape(16, 3).tolist()]
        self.reserves = reserves[1:].reshape(-1).tolist()

        self.blockPosition = self._board.index(OBSTACLE_CODE)
    

        self.init_Zobrist()
        
        self._compute_initial_hash()
        self._compute_initial_topPieces()
        
        
        
         
        # set the row and column mask 0 for the column and row and digaonal of the block, since these cant be won
        # per-instance copies, so the blocked lines of one game don't carry over to the next
        self.ROW_WINS = list(ROW_WINS)
        self.COLUMN_WINS = list(COLUMN_WINS)
        self.ROW_WINS[self.blockPosition // 4] = IMPOSSIBLE_MASK
        self.COLUMN_WINS[self.blockPosition % 4] = IMPOSSIBLE_MASK
        self.DIAGONAL_WIN_MASK = DIAGONAL_WIN_MASK
        self.DIAGONAL_WIN_MASK2 = DIAGONAL_WIN_MASK2
        if self.blockPosition % 5 ==0:
            self.DIAGONAL_WIN_MASK = IMPOSSIBLE_MASK
        if self.blockPosition in (3,6,9,12):
            self.DIAGONAL_WIN_MASK2 = IMPOSSIBLE_MASK
    
    
    def _compute_initial_topPieces(self):
        self.topPieces = [0,0]
        
        for i , cell in enumerate(self._board):
            size = cell.bit_length()-1
            if size == -1: continue
            
            self.topPieces[size % 2] |= (1 << i)
            
        
        
    
    def init_Zobrist(self):
        r = random.Random(ZOBRIST_SEED)
        # TODO: replace the numbers by the len of the board and reserves and number of bits of a cell
        self.zobristBoardHash = [[r.getrandbits(ZOBRIST_LENGHT) for _ in range(6)] for _ in range(16)] # hash of the board
        self.zobristPlayerHash = r.getrandbits(ZOBRIST_LENGHT) # hash of which turn it is to play
        self.zobristReservesHash = [[r.getrandbits(ZOBRIST_LENGHT)  for _ in range(4)]for _ in range(6)] # hash of the reserves.

    
    def _compute_initial_hash(self):
        self.currentHash = 0
        if self._player == 1:
            self.currentHash ^= self.zobristPlayerHash
        
        for i, numSize in enumerate(self.reserves):
            self.currentHash ^= self.zobristReservesHash[i][numSize]
        for cell_index , cell in enumerate(self._board):
            if cell_index == self.blockPosition: continue
            for i in range(cell.bit_length()): #guarranted to be less than 6,
                if cell & (1 << i) !=0: # check if bit is set.
                    self.currentHash ^= self.zobristBoardHash[cell_index][i]
        
    def execute_move(self, move: int) ->int:
        '''applies the move and returns who won after making this move : 0= no one, 1 = player1 won, 2 = player2 won'''
        self._apply_move(move)
        return 1+ self._checkWinner(move)


    def undo_move(self, move: int):
        self._apply_move(move, undo=True)


    def _apply_move(self, move: int, undo: bool = False):
        size, dst, src = decode_move(move)

        mover = 1 - self._player if undo else self._player
        other_player = 1 - mover

        piece = PIECES_BIT[mover][size]

        if src == 16:
            if undo:
                self._board[dst] ^= piece
                self.reserves[mover * 3 + size] += 1
            else:
                self._board[dst] |= piece
                self.reserves[mover * 3 + size] -= 1

        else:
            from_cell = dst if undo else src
            to_cell = src if undo else dst

            self._board[from_cell] ^= piece
            self._board[to_cell] |= piece

            from_mask = 1 << from_cell
            to_mask = 1 << to_cell

            self.topPieces[0] &= ~from_mask
            self.topPieces[1] &= ~from_mask

            new_top = self._board[from_cell].bit_length() - 1

            if new_top >= 0:
                self.topPieces[new_top % 2] |= from_mask

            self.topPieces[mover] |= to_mask
            self.topPieces[other_player] &= ~to_mask

        if src == 16:
            dst_mask = 1 << dst
            self.topPieces[0] &= ~dst_mask
            self.topPieces[1] &= ~dst_mask

            new_top = self._board[dst].bit_length() - 1

            if new_top >= 0:
                self.topPieces[new_top % 2] |= dst_mask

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
        
        if src == 16:
            newNumSize = mover *3 + size
        
          
                        
            self.currentHash ^= self.zobristReservesHash[newNumSize][self.reserves[newNumSize]]
            previousQuantityOffset = -1 if undo else 1
            self.currentHash ^= self.zobristReservesHash[newNumSize][self.reserves[newNumSize] + previousQuantityOffset]
        else:
            self.currentHash ^= self.zobristBoardHash[src][size*2 + mover]
        self.currentHash ^= self.zobristBoardHash[dst][size*2 + mover]
   
    
    def _checkWinner(self, lastMove : int)-> int:
        _ , dst ,src = decode_move(lastMove)
        ROW_WINS = self.ROW_WINS
        COLUMN_WINS = self.COLUMN_WINS
        for player in [self._player, 1- self._player]: # iterate over the top pieces of each player, starting with the one that is its turn to play
            playerTopPieces = self.topPieces[player]
            for cell in [dst , src]: # we must iterate over the dst and src since moving might have uncovered a piece under.
                # we first start with dst since there is more chance of having made a winning move on the destination tile
                if cell == 16: continue
                
                if (COLUMN_WINS[cell % 4] & playerTopPieces) == COLUMN_WINS[cell % 4]:
                    return player
                elif (ROW_WINS[cell // 4] & playerTopPieces) == ROW_WINS[cell // 4]:
                    return player
            
            if((self.DIAGONAL_WIN_MASK & playerTopPieces) ==self.DIAGONAL_WIN_MASK ):
                return player
            elif ((self.DIAGONAL_WIN_MASK2 & playerTopPieces )==self.DIAGONAL_WIN_MASK2 ):
                return player
        return -1
    
    def check_move_validity(self, move):
        size , dst , src = decode_move(move)
        
        if size <0 or size > 2 or dst < 0 or dst > 15 or src < 0 or src > 16 or src == dst: return False # incorrect values
        
        if src == self.blockPosition or dst == self.blockPosition: return False # moving onto, or from the block position
        
        if src ==16: 
            if self.reserves[self._player * 3 + size] == 0: return False # no more pieces of that size in the reserves
            
        else:
            topPiece = (self._board[src].bit_length() -1)
            trueSize=  topPiece // 2
            if trueSize!= size or topPiece % 2 != self._player: return False # the case where the src is empty is covered, source: trust me bro
        
        dstSize =  (self._board[dst].bit_length() -1)  //2
        
        # size from the move and the src size must be the same, and also must check if the player owns 
        return size > dstSize # src being empty is also englobed in this
    def get_valid_moves(self):
        # TODO
        # will apply soft move ordering: privilegiate moving from reserves, avoiding the block diagonal row and column
        
    
def encode_move(size: int , dst: int , src: int) -> int:
    move =0
    move |= size
    move |= (dst << 2 )
    move |= (src << 6)
    return move
def decode_move(move)-> tuple[int , int , int]:
    size = move & 3
    dst  = (move >> 2) & 15
    src = move >> 6
    return (size, dst, src)
    
def int_move_to_Move_class(move : int)-> Move:
    size , dst, src = decode_move(move)
    dstRow, dstColumn = int(dst /4) , dst % 4
    src = None if src ==16 else (int(src /4) , src % 4)
    return Move(src , (dstRow , dstColumn) , size)

def Move_to_int_move(move : Move)-> int:
    return encode_move(move.size , move.dest[0] *4 + move.dest[1], 16 if move.src is None else move.src[0] *4 + move.src[1]  )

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
def print_move(move):
    size , dst , src = decode_move(move)
    print(f'Size: {size}, dst: {dst}, src: {src}')

  
(np_board, reserves, obstacle, removed_size) = new_game(random.randrange(0,10000)) #(board, reserves, obstacle, removed_size)
my_board = board(np_board ,reserves ,1 )

initHash = my_board.currentHash


print(f'block position: {my_board.blockPosition}\nstarting player: {my_board._player}\nreserves: {my_board.reserves}')


first = encode_move(1 , 1 ,16)
second = encode_move( 2 , 4 ,16)
third = encode_move(1 ,  12 , 1) 
fourth = encode_move(2 ,  14 , 4) 
fifth = encode_move(0,  3 , 16) 
moves = [first, second, third ,fourth,fifth]


stack = [my_board.currentHash]

for move in moves:
    if not my_board.check_move_validity(move):
        print("there is an illegal move : " + str(moves.index(move)))
        exit()
    my_board.execute_move(move)
    stack.append(my_board.currentHash)
    
for move in reversed(moves):
    print(my_board.currentHash == stack.pop())
    my_board.undo_move(move)
print(my_board.currentHash == stack.pop())







