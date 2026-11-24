import numpy as np
from helpers import Move

OBSTACLE_CODE = 63 # only 1's

PIECES_BIT = [[1 , 4, 16],[ 2 , 8 , 32]]

#TODO add them to the operations on moves above for clarity
NUM_BITS_SIZE = 2
NUM_BITS_DST = 4
NUM_BITS_SRC = 6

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
    def __init__(self, board: np.ndarray, player: int) -> None: # run in step() of agent
        self._player = player # player to move
        self._board = [self._convertEntry(entry) for entry in board.reshape(16, 3).tolist()]
        self.blockPosition = self._board.index(OBSTACLE_CODE) # might not need to compute it, only if we expose a method like get bit position
        self.currentHash = self._compute_initial_hash()

        # will probably use the reserves
    
    
    def _compute_initial_hash(self):
        return 1
    
    def _convertEntry(self, entry : np.ndarray) -> int:
        # entry has type [s,m,l], with player1 and player2
        # we convert it into integer, with only the 6 first bits mattering: l_2 l_1 m_2 m_1 s_2 s_1, where l_2=1 means that player2 has its large piece there.
        representation =0
        for i ,player in enumerate(entry):
            if player ==0: continue # empty slot
            
            if player == 3:
                return OBSTACLE_CODE
            player-=1
    
            representation |= PIECES_BIT[player][i]
        return representation

    def make_move(self , move: int): # we dont specify player since the board already knows which turn is it to play
        '''This assumes that moves are legal'''
        self._apply_move(move)
        

    def undo_move(self , move: int):
        '''This assumes that moves are legal''' 
        size , dst, src = decode_move(move)
    
        
        if src != 16: # we can undo a switch via a normal _apply_move
            self._apply_move(encode_move(size , src ,dst))
        else:
            # in the future might add a parameter to _apply_move so that it handles placement undo moves
            bitToRemove = self._board[dst].bit_length()-1
            self._board[dst] ^= (1<< bitToRemove)
            # also need to update the hash
            # in the future if we have have the reserves in the board class we will need to update them
            self._player = 3-self._player
            
         
        pass
    def _apply_move(self , move: int):
        '''Private method: use make_move instead'''
        size , dst , src = decode_move(move)
        if src !=16: # its not a placement, just swicht
            #size = self._board[src] # if we decide that the size field is not relevant 
            bitToRemove = self._board[src].bit_length()-1
            self._board[src] ^= (1 << bitToRemove) 
            pass
        
        self._board[dst] |= PIECES_BIT[self._player][size]

    
        # also need to update the hash
        # in the future if we have have the reserves in the board class we will need to update them
        self._player = 3-self._player 
        pass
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


# testing real quick
move = Move((2,3) , (1,3 ) , 0)
move_int = Move_to_int_move(move)
reverse = int_move_to_Move_class(move_int)
again = Move_to_int_move(reverse)

print(reverse.__eq__(move))
print(again ==move_int )

