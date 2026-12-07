"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import Move
import constants
from constants import SMALL, LARGE, MEDIUM, OBSTACLE , MAX_PLIES
import random
import numpy as np
import time

OPEN, ME, OPPONENT = 0, 2, 1 # DO NOT TOUCH

# PARAMETERS FOR MOVE ORDERING 

MOVE_SIZE_ORDERING_PLACEMENT = (LARGE, MEDIUM, SMALL) # moves from the reserve use these sizes in this order
MOVE_SIZE_ORDERING_BOARD_MOVE = (SMALL, MEDIUM, LARGE) # moves from a src -> dst privilegiate the sizes in this order

MOVE_ONTO_ORDERING_PLACEMENT = (OPPONENT, OPEN, ME)  # privilegiate moves from reserves to go onto 
MOVE_ONTO_ORDERING_BOARD_MOVE = (OPPONENT, OPEN, ME)  # privilegiate moves src->dst to go onto the cells occupied
PRIVILEGIATE_PLACEMENTS = True # privilegiate moves that move from the reserves onto the board

# its not a parameter but we also privilegiate the moves that are part of the most lines that can win, i.e cells in the same row or column or diagonal as block are part of 1 or 2 winning lines, while the others are part of 2 or 3 winning lines.

# END OF PARAMETERS FOR MOVE ORDERING

OBSTACLE_CODE = 63 # only 1's

PIECES_BIT = [[1, 4, 16], [2, 8, 32]]

NUM_BITS_SIZE = 2
NUM_BITS_DST = 4
NUM_BITS_SRC = 5

SIZE_MASK = (1 << NUM_BITS_SIZE) - 1
DST_SHIFT = NUM_BITS_SIZE
DST_MASK = (1 << NUM_BITS_DST) - 1
SRC_SHIFT = NUM_BITS_SIZE + NUM_BITS_DST
PLACEMENT_SRC = 16

MoveTuple = tuple[int, int, int]


ROW_WIN_MASK = 0b1111
COLUMN_WIN_MASK = 0b0001_0001_0001_0001

MAIN_DIAGONAL = (0, 5, 10, 15)
ANTI_DIAGONAL = (3, 6, 9, 12)

MAIN_DIAGONAL_WIN_MASK = sum(2**i for i in  MAIN_DIAGONAL)
ANTI_DIAGONAL_WIN_MASK = sum(2**i for i in  ANTI_DIAGONAL)

ROW_WINS = [ROW_WIN_MASK , ROW_WIN_MASK << 4 , ROW_WIN_MASK << 8 , ROW_WIN_MASK << 12]
COLUMN_WINS = [COLUMN_WIN_MASK , COLUMN_WIN_MASK << 1 , COLUMN_WIN_MASK << 2 , COLUMN_WIN_MASK << 3 ]
ALL_LINES = ROW_WINS + COLUMN_WINS + [MAIN_DIAGONAL_WIN_MASK, ANTI_DIAGONAL_WIN_MASK]

ZOBRIST_LENGHT = 64
ZOBRIST_SEED = 1469598103934

CENTER, EDGE, CORNER = 0, 1, 2

CELL_TYPE = [
    CORNER, EDGE,   EDGE,   CORNER,
    EDGE,   CENTER, CENTER, EDGE,
    EDGE,   CENTER, CENTER, EDGE,
    CORNER, EDGE,   EDGE,   CORNER
]

# these move tables are indexed TABLE[size][src][dst], so its a bit faster in the generate_valid_moves method,
# compared to the MoveTuple which is (size , dst, src)
MOVE_TO_INT_TABLE = tuple(tuple(tuple(size | dst << DST_SHIFT | src << SRC_SHIFT for dst in range(16))for src in range(17) ) for size in range(3))
MOVE_TABLE = tuple(tuple(tuple((size , dst , src) for dst in range(16))for src in range(17) ) for size in range(3))
MOVE_TUPLE_TO_MOVE_TABLE = tuple(tuple(tuple(Move(None if src == PLACEMENT_SRC else (int(src /4) , src % 4), (dst //4 , dst % 4),size) for dst in range(16))for src in range(17) ) for size in range(3))
USE_TT = True
USE_SYMMETRY = True

class Board:
     
    def step(self, board: np.ndarray, reserves: np.ndarray, player: int) -> None: # called everytime we step()
        
        self._player = player - 1 # convert 1->0 , 2->1 
        self._board = [int_from_cell_entry(entry) for entry in board.reshape(16, 3)]
        self.reserves = reserves[1:].reshape(-1).tolist()
        
        self._compute_initial_hash()
        self._compute_initial_top_sizes()
        self._compute_initial_top_mask()
        self._compute_initial_piece_mask()
        
    
    def __init__(self, board: np.ndarray , reserves : np.ndarray, player: int) -> None: # the work here is done once
       
        self.block_position = int(np.flatnonzero(board[:, :, 0] == OBSTACLE)[0])
        self.block_bit = 1 << self.block_position
        self.size_removed = reserves[player].tolist().index(2)
        print(f'size removed {self.size_removed}, block position: {self.block_position}')

        self.init_zobrist()        
    
        self.active_lines = tuple(line for line in ALL_LINES if (line & self.block_bit) == 0)
        
        self.winning_lines_per_cell = [self.get_lines_for_cell(cell_index) for cell_index in range(16)] + [()] #last is for a placement
        self.cell_order = sorted((c for c in range(16) if c != self.block_position), key=lambda c: -len(self.winning_lines_per_cell[c]))
        self.cell_order_reversed = self.cell_order[::-1]
         
        self.has_symmetry = False
        self.main_diagonal = False
        
        if USE_SYMMETRY and CELL_TYPE[self.block_position] != EDGE:
            self.main_diagonal = False
            if self.block_position in MAIN_DIAGONAL:
                self.has_symmetry = True
                self.main_diagonal = True
                self.DIAGONAL_MAP = [((i & 3) << 2) | (i >> 2) for i in range(16)] + [PLACEMENT_SRC]
            elif self.block_position in ANTI_DIAGONAL:
                self.has_symmetry = True
                self.DIAGONAL_MAP = [15 - ((i & 3) * 4 + (i >> 2)) for i in range(16)] + [PLACEMENT_SRC]
                
                
    
    def get_lines_for_cell(self, cell_index):
        cell_bit = 1 << cell_index
        return tuple(line for line in self.active_lines if line & cell_bit)
            
    '''
    self.top_mask[0] = cells for which player0 small piece is on top
    self.top_mask[1] = cells for which player1 small piece is on top
    self.top_mask[2] = cells for which player0 medium piece is on top
    self.top_mask[3] = cells for which player1 medium piece is on top
    self.top_mask[4] = cells for which player0 large piece is on top
    self.top_mask[5] = cells for which player1 large piece is on top
    '''
    
    def _compute_initial_top_mask(self):
        self.top_mask = [0] * 6 
        
        for cell_index, cell in enumerate(self._board):
            if cell == 0 or cell_index == self.block_position: continue
            self.top_mask[cell.bit_length() - 1] |= 1 << cell_index
    
    
    '''
        self.pieces_mask[0] = cells for which player0 has a small piece
        self.pieces_mask[1] = cells for which player1 has a small piece
        self.pieces_mask[2] = cells for which player0 has a medium piece
        and so on...
    '''
    def _compute_initial_piece_mask(self):
        self.pieces_mask = [0]  *6
        for cell_index, cell in enumerate(self._board):
            if cell_index == self.block_position: continue
            cell_bit = 1 << cell_index
            while cell:
                bit = cell & -cell
                self.pieces_mask[bit.bit_length()-1] |= cell_bit
                cell &= cell-1
  
    def init_zobrist(self):
        r = random.Random(ZOBRIST_SEED)
        # TODO: replace the numbers by the len of the board and reserves and number of bits of a cell
        self.zobrist_board_hash = [[r.getrandbits(ZOBRIST_LENGHT) for _ in range(6)] for _ in range(16)] # hash of the board
        self.zobrist_player_hash = r.getrandbits(ZOBRIST_LENGHT) # hash of which turn it is to play
        self.zobrist_reserves_hash = [[r.getrandbits(ZOBRIST_LENGHT)  for _ in range(4)]for _ in range(6)] # hash of the reserves.

    
    def _compute_initial_hash(self):
        self.current_hash = 0
        self.symmetric_hash = 0
        if self._player == 1:
            self.current_hash ^= self.zobrist_player_hash
    
        for i, num_size in enumerate(self.reserves):
            self.current_hash ^= self.zobrist_reserves_hash[i][num_size]
            
        self.symmetric_hash = self.current_hash # this does not change when the board gets reversed
        
        
        for cell_index , cell in enumerate(self._board):
            if cell_index == self.block_position: continue
             
            for i in range(cell.bit_length()): #guarranted to be less than 6,
                if cell & (1 << i) !=0: # check if bit is set.
                    self.current_hash ^= self.zobrist_board_hash[cell_index][i]
                    
                    if self.has_symmetry:
                        self.symmetric_hash ^= self.zobrist_board_hash[self.DIAGONAL_MAP[cell_index]][i]
    
    def _compute_initial_top_sizes(self):
        self.top_sizes = [0 for _ in range(16)]
        for index , cell in enumerate(self._board):
            if index == self.block_position:
                self.top_sizes[index] = 3
                continue
            self.top_sizes[index] =(cell.bit_length()-1) //2
               
    
    
    def execute_move(self, move: MoveTuple) ->int:
        '''applies the move and returns who won after making this move : 0 = no one, 1 = player1 won, 2 = player2 won'''
        self._apply_move(move)
        return 1 + self._check_winner(move)


    def undo_move(self, move: MoveTuple):
        self._apply_move(move, undo=True)


    def _apply_move(self, move: MoveTuple, undo: bool = False):
        size, dst, src = move

        mover = 1 - self._player if undo else self._player

        piece = PIECES_BIT[mover][size]

        if src == PLACEMENT_SRC:
            old_top = self._board[dst].bit_length() - 1
            dst_mask = 1 << dst
            
            if undo:
                self._board[dst] ^= piece
                self.reserves[mover * 3 + size] += 1
                self.pieces_mask[mover+ size*2]^= dst_mask
            else:
                self._board[dst] |= piece
                self.reserves[mover * 3 + size] -= 1
                self.pieces_mask[mover+ size*2]|= dst_mask


            new_top_from_cell = self._board[dst].bit_length() - 1
            self.top_sizes[dst] = new_top_from_cell // 2 
            
            if old_top != -1:
                self.top_mask[old_top] &= ~dst_mask
            if new_top_from_cell != -1:  
                self.top_mask[new_top_from_cell] |= dst_mask
                

        else:
            from_cell = dst if undo else src
            to_cell = src if undo else dst
            
            old_to_top = self._board[to_cell].bit_length() - 1
            old_from_top = self._board[from_cell].bit_length() - 1

            self._board[from_cell] ^= piece
            self._board[to_cell] |= piece

            from_mask = 1 << from_cell
            to_mask = 1 << to_cell


            new_top_from_cell = self._board[from_cell].bit_length() - 1
            self.top_sizes[from_cell] = new_top_from_cell // 2 # piece under it, or -1 if the cell is now empty
            self.top_sizes[to_cell] = size
            
            self.pieces_mask[mover + size*2]|= to_mask
            self.pieces_mask[mover  + size*2]^= from_mask
            

            if new_top_from_cell >= 0:
                self.top_mask[new_top_from_cell] |= from_mask # add the new size of the from size

            # remove the previous sizes
            if old_from_top != -1:
                self.top_mask[old_from_top] &= ~from_mask
            if old_to_top != -1:
                self.top_mask[old_to_top] &= ~to_mask
                
            self.top_mask[size *2 + mover] |= to_mask

        self.update_hash(size, dst, src , mover,undo)
        self._player = 1 - self._player
            
    def get_top_piece(self, cell: int)-> tuple [int , int]: 
        '''
        returns the size and who owns the top piece: (player , size)'''
        if cell == self.block_position: return (0, 3)
        most = self._board[cell].bit_length() - 1
        if(most == -1): return (0, 0)
        return (1 + most % 2, most // 2)

    def owned_by(self, cell: int): # between 0 1 2 or 3
        if cell == self.block_position: return 3
        most = self._board[cell].bit_length() - 1
        if most == -1: return 0
        return 1 + most % 2
    
    def update_hash(self, size, dst, src, mover, undo = False):
    
        self.current_hash ^= self.zobrist_player_hash
        self.symmetric_hash ^= self.zobrist_player_hash
        
        if src == PLACEMENT_SRC:
            new_num_size = mover * 3 + size
                
            previous_quantity_offset = -1 if undo else 1
            self.current_hash ^= self.zobrist_reserves_hash[new_num_size][self.reserves[new_num_size]]
            self.current_hash ^= self.zobrist_reserves_hash[new_num_size][self.reserves[new_num_size] + previous_quantity_offset]
            
            if self.has_symmetry:
                self.symmetric_hash ^= self.zobrist_reserves_hash[new_num_size][self.reserves[new_num_size]]
                self.symmetric_hash ^= self.zobrist_reserves_hash[new_num_size][self.reserves[new_num_size] + previous_quantity_offset]
                
        else:
            self.current_hash ^= self.zobrist_board_hash[src][size*2 + mover]
            
            if self.has_symmetry:
                
                self.symmetric_hash ^= self.zobrist_board_hash[self.DIAGONAL_MAP[src]][size*2 + mover]
                
        self.current_hash ^= self.zobrist_board_hash[dst][size * 2 + mover]
        if self.has_symmetry:
            self.symmetric_hash ^= self.zobrist_board_hash[self.DIAGONAL_MAP[dst]][size*2 + mover]
    
    def _check_winner(self, last_move: MoveTuple) -> int:
        # we are checking SRC because moving a piece might have uncovered one under it at src.
        # dst comes first since the winning move is most likely on the destination tile
        lines_per_cell = self.winning_lines_per_cell
        _, dst, src = last_move
        lines = lines_per_cell[dst] + lines_per_cell[src]
        p = self._player
        tm = self.top_mask
        for player in (p, 1 - p): # start with the player whose turn it is to play, because of rule 26
            player_top_pieces = tm[player] | tm[player + 2] | tm[player + 4]
            for line in lines:
                if player_top_pieces & line == line:
                    return player
        return -1
    
    def check_move_validity(self, move: MoveTuple):
        size , dst , src = move
        
        if size < 0 or size > 2 or dst < 0 or dst > 15 or src < 0 or src > PLACEMENT_SRC or src == dst: return False # incorrect values
        
        if src == self.block_position or dst == self.block_position: return False # moving onto, or from the block position
        
        if src == PLACEMENT_SRC: 
            if self.reserves[self._player * 3 + size] == 0: return False # no more pieces of that size in the reserves
            
        else:
            top_piece = (self._board[src].bit_length() - 1)
            true_size = top_piece // 2
            if true_size!= size or top_piece % 2 != self._player: return False # the case where the src is empty is covered, source: trust me bro
        
        dst_size = (self._board[dst].bit_length() - 1) // 2
        
        # size from the move and the src size must be the same, and also must check if the player owns 
        return size > dst_size # src being empty is also englobed in this
    
    def highest_reserve_size(self, player: int) -> int:
        for size in (2, 1, 0):
            if self.reserves[player * 3 + size]:
                return size
        return -1 
    

    def get_valid_moves(self) -> list[MoveTuple]: 
        forced, winning = self.get_forced_moves()
        if winning:
            return forced
         
        me = self._player
        top = self.top_sizes
        board = self._board
        
        
        # cells for which each size can be put on.
        cells = self.cell_order
        targets = ([c for c in cells if top[c] < 0],
                   [c for c in cells if top[c] < 1],
                   [c for c in cells if top[c] < 2])

        # placements from the reserves
        placements = ([], [], [])
        base = me * 3
        for size in MOVE_SIZE_ORDERING_PLACEMENT:
            moves_row = MOVE_TABLE[size][PLACEMENT_SRC]
            if self.reserves[base + size]:
                for dst in targets[size]:
                    top_bit = board[dst].bit_length() - 1 # -1 = empty,
                    placements[OPEN if top_bit < 0 else (ME if top_bit & 1 == me else OPPONENT)].append(moves_row[dst])

        # moves that are not placements
        sources = ([], [], [])
        own = self.top_mask[me] | self.top_mask[me + 2] | self.top_mask[me + 4]
        for src in self.cell_order_reversed:
            if own >> src & 1: # check if own that cell 
                sources[top[src]].append(src)

        board_moves = ([], [], [])
        for size in MOVE_SIZE_ORDERING_BOARD_MOVE:
            for src in sources[size]:
                moves_row = MOVE_TABLE[size][src]
                for dst in targets[size]:
                    top_bit = board[dst].bit_length() - 1
                    board_moves[OPEN if top_bit < 0 else (ME if top_bit & 1 == me else OPPONENT)].append(moves_row[dst])

        p0, p1, p2 = MOVE_ONTO_ORDERING_PLACEMENT
        b0, b1, b2 = MOVE_ONTO_ORDERING_BOARD_MOVE
        placement_moves = placements[p0] + placements[p1] + placements[p2]
        moves_on_board = board_moves[b0] + board_moves[b1] + board_moves[b2]
        moves = placement_moves + moves_on_board if PRIVILEGIATE_PLACEMENTS else moves_on_board + placement_moves
        if forced:
            forced_set = set(forced)
            return forced + [m for m in moves if m not in forced_set]
        return moves
    
    
    def get_forced_moves(self) -> tuple[list[MoveTuple], bool]:
        me = self._player
        opp = 1 - me
        tm = self.top_mask
        top = self.top_sizes
        board = self._board
        reserves = self.reserves
        lines_per_cell = self.winning_lines_per_cell
        mine = tm[me] | tm[me + 2] | tm[me + 4] # cells for which the player has the top piece
        opp_cells = tm[opp] | tm[opp + 2] | tm[opp + 4] # cells for which the opponent has the top piece
        reserve = self.highest_reserve_size(me)
        opp_reserve = self.highest_reserve_size(opp)

        sources = ([], [], []) #the pieces you can move on the board, and it each represents a size
        # (src , bit , under) : bit = the top bit you will move, under = the player that is below the top bit 
        
        
        for size in range(3): # append all the possible moves that are theorethically possible
            piece = PIECES_BIT[me][size]
            bits = tm[me + 2 * size]
            while bits:
                bit = bits & -bits
                bits ^= bit
                src = bit.bit_length() - 1
                under = (board[src] ^ piece).bit_length() - 1
                sources[size].append((src, bit, under & 1 if under >= 0 else -1))

        threat_lines = []
        missing_cells = owned_cells = blocker_cells = 0
        
        # start of checking the moves that can make the player win
        for line in self.active_lines:
            missing = line & ~mine # missing cells to complete the line
            if missing and not missing & (missing - 1): # if its missing only 1 cell
                dst = missing.bit_length() - 1
                if reserve > top[dst]:
                    return [MOVE_TABLE[reserve][PLACEMENT_SRC][dst]], True # this wins the current player, not the opponent
                
                for size in range(top[dst] + 1, 3): 
                    for src, src_bit, revealed in sources[size]:
                        if line & src_bit and revealed != me:
                            continue
                        if revealed == opp:
                            after = (opp_cells | src_bit) & ~missing
                            if any(after & l == l for l in lines_per_cell[src]): #  check rule 26, if removing the top piece will make the enemy win
                                continue
                        return [MOVE_TABLE[size][src][dst]], True # winning by moving from one place to another
                continue 
            # end of checking the moves that can make the player win
            
            missing = line & ~opp_cells
            if not missing or missing & (missing - 1): # checking if the opponent is missing more than one cells for the given line
                continue
            dst = missing.bit_length() - 1 
            opp_best = opp_reserve
            for size in (LARGE, MEDIUM, SMALL):
                if size <= opp_best:
                    break
                if tm[opp + 2 * size] & ~line: # whether opponent has a piece of this size on the board that they can move on the missing cell
                    opp_best = size
                    break
            if top[dst] >= opp_best:
                blocker_cells |= missing
                continue # the opponent cant cover the last cell missing, since it is bigger than everything he has
            threat_lines.append(line) # after all these checks, it is a threat line
            missing_cells |= missing # the missing cells that we need to cover
            owned_cells |= line & opp_cells # the cells that are part of the line that we need to cover to prevent opponent from winning

        if not threat_lines:
            return [], False

        allowed = threat_lines[0]
        for line in threat_lines[1:]:
            allowed &= line
        if not allowed:
            allowed = threat_lines[0]
        # allowed = the cells that we need to cover. If there is two threat lines, then we need to cover the cell that is part of both lines
        base = me * 3
        large, placements, board_moves = [], [], []
        for cells, on_missing in ((allowed & missing_cells, True), (allowed & owned_cells, False)):
            # first pass is to cover the missing cell on the lines, second pass is to cover the cells that the opponent already own on the line
            while cells:
                bit = cells & -cells
                cells ^= bit
                cell = bit.bit_length() - 1
                floor = max(top[cell], opp_reserve) if on_missing else top[cell] # floor is the size that we need to cover. 
                for size in range(2, floor, -1):
                    if reserves[base + size]: # if in the reserves we have enough of the size we need, add a move 
                        (large if size == 2 else placements).append(MOVE_TABLE[size][PLACEMENT_SRC][cell])
                for size in range(2, floor, -1):
                    moves_table = MOVE_TABLE[size]
                    for src, src_bit, revealed in sources[size]:
                        if src_bit & blocker_cells:
                            continue
                        if revealed == opp: # checking: if the player moves one of his pieces, and the piece underneath is a opponent, need to check if the piece under will make the opponent win
                            after = (opp_cells | src_bit) & ~bit
                            if any(after & l == l for l in lines_per_cell[src]):
                                continue
                        (large if size == 2 else board_moves).append(moves_table[src][cell])

        return large + placements + board_moves, False
   
def move_from_move_tuple(move : MoveTuple) -> Move:
    
    size , dst, src = move
    return MOVE_TUPLE_TO_MOVE_TABLE[size][src][dst]

def move_tuple_from_move(move : Move) -> MoveTuple:
    return (move.size , move.dest[0] *4 + move.dest[1], PLACEMENT_SRC if move.src is None else move.src[0] *4 + move.src[1])

def int_from_cell_entry(entry: np.ndarray) -> int:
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

def encode_move(move: MoveTuple)-> int:
    size , dst , src = move
    return MOVE_TO_INT_TABLE[size][src][dst]

def decode_move(move: int) -> MoveTuple:
    return MOVE_TABLE[move & SIZE_MASK][move >> SRC_SHIFT][(move >> DST_SHIFT) & DST_MASK]
   

class Timeout(Exception):
    pass



STATS_FORMAT = "ply: %d, Deadline passed: %d. deadline ratio : %.0f%% \n num keys in tt_table: %d, highest depth: %d at ply: %d, average # of moves: %d"

LINE_WEIGHTS = (0, 1, 4, 1000 , 0) # score of an open line by its number of top pieces (0 to 4)
OPPONENT_LINE_WEIGHTS = (0, 0, 1, 2, 0)
SMALL_DEFENDING_3_LINE = 125

# strength of a top piece by its size
SMALL_STRENGHT = 6
MEDIUM_STRENGHT = 8
LARGE_STRENGHT = 9

BURIED_SMALL = 5 
BURIED_MEDIUM = 7

def evaluate(b: Board, player: int):
    """Score the position for `player`: open lines of `player` count plus, the opponent's count minus.

    A line is open for a player if no opponent piece is on top in any of its cells. More pieces
    in an open line are worth much more (weights grow quickly).
    """
    tm = b.top_mask
    p = player - 1
    mine = tm[p] | tm[p + 2] | tm[p + 4] # my small, medium and large pieces
    theirs = tm[1 - p] | tm[3 - p] | tm[5 - p] # their small, medium and large pieces
    score = 0
    pm = b.pieces_mask
    
    for line in b.active_lines:

        x = mine & line
        y = theirs & line

        if x:
            if not y:
                score += LINE_WEIGHTS[x.bit_count()]
            elif x.bit_count() == 3 and y & tm[1 - p]: # 4th cell is an opponent small: gobble it to win
                score += SMALL_DEFENDING_3_LINE
        elif y:
            score -= OPPONENT_LINE_WEIGHTS[y.bit_count()]
    
    # section about the strenght of the top pieces 
    my_strenght = tm[p].bit_count() * SMALL_STRENGHT +  tm[p + 2].bit_count() * MEDIUM_STRENGHT + tm[p + 4].bit_count() * LARGE_STRENGHT
    their_strenght = tm[1-p].bit_count() * SMALL_STRENGHT +  tm[3-p].bit_count() * MEDIUM_STRENGHT + tm[5-p].bit_count() * LARGE_STRENGHT

    # section about the pieces being buried under our opponents pieces
    small_buried = BURIED_SMALL * ((pm[1-p] & mine).bit_count() - (pm[p] & theirs).bit_count() )
    medium_buried = BURIED_MEDIUM * ((pm[1-p +2] & mine).bit_count() - (pm[p + 2] & theirs).bit_count()  ) 
    
    return score + (my_strenght - their_strenght) + small_buried + medium_buried


WIN = 1_000_000

# bound types
EXACT, LOWER, UPPER = 0, 1, 2

TranspositionEntry = tuple[int, int , int , int]

@register_agent("student_agent")
class StudentAgent(Agent):

    def __init__(self, seed=None):
        super().__init__()
        self.name = "StudentAgent"
        self.deadline = 0
        self.calls = 0
        self.board : Board = None
        self.transposition_table : dict[int , TranspositionEntry] = {}
        # transposition has values ()
        self.game_positions = set() # hashes of the positions reached in the real game, 
        self.path = set() # hashes of the positions on the line currently being searched
        self.deadline_passed = 0 # number of times the timeout exception was called
        self.highest_depth_reached = 0
        self.highest_depth_ply = 0
        self.total_moves = 0
        print("================new game===============")
    
    
    def step(self, board : np.ndarray, reserves: np.ndarray, player: int, opponent: int):
        # stop 100ms before the deadline, we may want to think of a better way to stop
        self.deadline = time.perf_counter() + constants.STEP_TIME_LIMIT - 0.10

        if len(self.transposition_table) >= 1_800_000: # should not happen in practice
            self.transposition_table.clear()
            print("overflowed the transposition table")

        self.ply = 2 * self.calls + player - 1 # player 1 always moves first
        self.calls += 1

        if not self.board:
            self.board = Board(board, reserves, player)

        self.board.step(board, reserves, player)
        self.game_positions.add(self.board.current_hash)

        moves = self.board.get_valid_moves()
        self.total_moves += len(moves)

        tt_move = self.tt_move()
        if tt_move is not None:
            try:
                moves.remove(tt_move)
                moves.insert(0, tt_move)
            except ValueError:
                pass

        value = 0
        best = moves[0]
        found_with_first = False
        for depth in range(1, MAX_PLIES - self.ply+1):
            self.partial_best = None
            try:
                value, best, scores = self.search_root(player, depth, moves)
                if best == moves[0]:
                    if not found_with_first:
                        #print(f'the first move of the list was the best at depth {depth}')
                        found_with_first = True
                else:
                    print(f'at higher depth found a better move than first. Depth = {depth} , move index : {moves.index(best)}')
            except Timeout:
                if self.partial_best is not None:
                    best = self.partial_best
                self.deadline_passed+=1
                break
            moves.sort(key= lambda m : -scores[m] )

            if abs(value) >= WIN - 1000:
                break
        if depth > self.highest_depth_reached:
            self.highest_depth_reached = depth 
            self.highest_depth_ply = self.ply
        # We need to add to game_positions the move we will play 
        self.board.execute_move(best)
        self.game_positions.add(self.board.current_hash)
        self.board.undo_move(best)
        
        
        if abs(value) >= WIN - 1000:
            stats = STATS_FORMAT % (self.ply, self.deadline_passed, 100 * self.deadline_passed / self.calls,
                    len(self.transposition_table), self.highest_depth_reached, self.highest_depth_ply,
                    self.total_moves / self.calls)
            n = WIN - abs(value)
            print(f'{"Proven" if n >1 else "immediate" if n==0 else "next move" } {"win" if value > 0 else "loss"} at ply {self.ply + n} ({n}). {stats}\n')
            
        elif self.calls == 50:
            stats = STATS_FORMAT % (self.ply, self.deadline_passed, 100 * self.deadline_passed / self.calls,
                    len(self.transposition_table), self.highest_depth_reached, self.highest_depth_ply,
                    self.total_moves / self.calls)
            print(f'Last Call. {stats} \n')
        
        print("-----------end of step------------------")
        return move_from_move_tuple(best)

    def tt_move(self) -> MoveTuple | None:
        b = self.board
        entry = self.transposition_table.get(b.current_hash)
        mirrored = False
        if entry is None and b.has_symmetry:
            entry = self.transposition_table.get(b.symmetric_hash)
            mirrored = True
        if entry is None or entry[3] == UPPER:
            return None
     
        size, dst, src = decode_move(entry[1])
        if mirrored:
            m = b.DIAGONAL_MAP
            return (size, m[dst], m[src])
        return (size, dst, src)

    def search_root(self, player: int, depth: int, moves: list[MoveTuple]):
        best_value, best_move = -2 * WIN, moves[0]
        alpha = -2 * WIN  
        scores : dict[MoveTuple , int]= {}
        for mv in moves:
            value = self.value_after(player, mv, depth, alpha, 2 * WIN, self.ply, 0)
            scores[mv] = value
            if value > best_value:
                best_value, best_move = value, mv
                self.partial_best = mv
            alpha = max(alpha, value)
        return best_value, best_move , scores

    def value_after(self, player: int, mv: MoveTuple, depth: int, alpha: int, beta: int, ply: int, dist: int):
        """Value for `player` of playing `mv` now, searched `depth` plies deep (including mv)."""
        #if not self.board: raise RuntimeError("board not yet created") # should not happen

        w = self.board.execute_move(mv)
        try:
            if w:
                return (WIN - dist) if w == player else -(WIN - dist)
            if ply + 1 >= constants.MAX_PLIES:
                return 0
            return -self.negamax(3 - player, depth - 1, -beta, -alpha, ply + 1, dist + 1)
        finally: 
            # finally runs before the returns in the try
            self.board.undo_move(mv)
            
            

    def negamax(self, player: int, depth: int, alpha: int, beta: int, ply: int, dist: int):
        """Value of the position for `player`, who is to move."""

        if time.perf_counter() > self.deadline:
            raise Timeout

        # repetition: the position was already reached in the game or earlier on this line, so both sides can guarrantee a draw
        key = self.board.current_hash
        if key in self.path or key in self.game_positions:
            return 0
        # transposition table
        contains = self.transposition_table.get(key)
        if contains is None and self.board.has_symmetry:
            contains = self.transposition_table.get(self.board.symmetric_hash)
            if contains is not None:
                value, move, entry_depth, bound = contains
                size, dst, src = decode_move(move)
                mirror = self.board.DIAGONAL_MAP
                contains = (value, encode_move((size, mirror[dst], mirror[src])), entry_depth, bound)
                #if depth >1: print("found through symmetry at depth: " + str(depth) + " at ply: " + str(ply) + " original ply = "+ str(ply - dist))
       
            
                
        suggested = None       
        if contains is not None:
            value, move, entry_depth, bound = contains
            if value >= WIN - 1000: # if this board state provides a known win for either player
                value -= dist
                if bound != UPPER:
                    return value
            elif value <= -(WIN - 1000):
                value += dist
                if bound != LOWER:
                    return value

            if entry_depth >= depth:
                if bound == EXACT: 
                    return value
                if bound == LOWER and value >= beta:
                    return value 
                if bound == UPPER and value <= alpha:
                    return value  
            suggested = decode_move(contains[1])
        if depth == 0:
            return evaluate(self.board, player)

        self.path.add(key)
        try:
            alpha_orig = alpha # for comparing against the boundType
            best = - 2 * WIN
            best_move: MoveTuple | None = None

            if suggested is not None and self.board.check_move_validity(suggested):
                value = self.value_after(player, suggested, depth, alpha, beta, ply, dist)
                best = value
                best_move = suggested
                if value > alpha:
                    alpha = value

            if alpha < beta or best_move is None:
                moves = self.board.get_valid_moves()
                if not moves:
                    return -(WIN - dist)
                if best_move is None:
                    best_move = moves[0]
                for mv in moves:
                    if mv == suggested:
                        continue
                    value = self.value_after(player, mv, depth, alpha, beta, ply, dist)
                    
                    if value > best:
                        best = value
                        if value > alpha:
                            alpha = value
                            best_move = mv
                            if alpha >= beta:
                                break
            
            if best <= alpha_orig:
                bound_type = UPPER # the real value is at most best
            elif best >= beta:
                bound_type = LOWER # the real value is at least best
            else:
                bound_type = EXACT
            stored = best
            if stored >= WIN - 1000:
                stored += dist
            elif stored <= -(WIN - 1000):
                stored -= dist

            if USE_TT:
                size, dst, src = best_move
                # (evaluation: int, best move: Move, depth: int, bound: BoundType)
                self.transposition_table[key] = (stored , MOVE_TO_INT_TABLE[size][src][dst], depth , bound_type)

            return best
        finally:
            self.path.discard(key)
