mod config;

use crate::threat_inputs::ThreatInputs;
use bullet_lib::{
    game::{inputs::SparseInputType, outputs::MaterialCount},
    nn::{
        optimiser::{AdamW, AdamWParams},
        Shape,
    },
    trainer::{
        save::SavedFormat,
        schedule::{lr, wdl, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{
        loader::{self, ViriFilter},
        ValueTrainerBuilder,
    },
};
use config::*;
use rand::{rng, Rng};
use std::cell::{Cell, RefCell};
use viriformat::{
    chess::{board::Board, chessmove::Move},
    dataformat::WDL,
};

fn piece_count_acceptance(board: &Board) -> f64 {
    // from pawnnochio training scripts
    #[rustfmt::skip]
    const DESIRED_DISTRIBUTION: [f64; 33] = [
        0.018411966423, 0.020641545085, 0.022727271053,
        0.024669162740, 0.026467201733, 0.028121406444,
        0.029631758462, 0.030998276198, 0.032220941240,
        0.033299772000, 0.034234750067, 0.035025893853,
        0.035673184944, 0.036176641754, 0.036536245870,
        0.036752015705, 0.036823932846, 0.036752015705,
        0.036536245870, 0.036176641754, 0.035673184944,
        0.035025893853, 0.034234750067, 0.033299772000,
        0.032220941240, 0.030998276198, 0.029631758462,
        0.028121406444, 0.026467201733, 0.024669162740,
        0.022727271053, 0.020641545085, 0.018411966423,
    ];

    thread_local! {
        static PIECE_COUNT_STATS: RefCell<[u64; 33]> = const { RefCell::new([0; 33]) };
        static PIECE_COUNT_TOTAL: Cell<u64> = const { Cell::new(0) };
    }

    let pc = board.pieces.occupied().count() as usize;
    let count = PIECE_COUNT_STATS.with_borrow_mut(|stats| {
        stats[pc] += 1;
        stats[pc]
    });
    let total = PIECE_COUNT_TOTAL.with(|t| {
        let total = t.get() + 1;
        t.set(total);
        total
    });
    let frequency = count as f64 / total as f64;

    let acceptance = 0.5 * DESIRED_DISTRIBUTION[pc] / frequency;
    acceptance.clamp(0., 1.)
}

fn wdl_acceptance(wdl: WDL) -> f64 {
    // Win, Draw, Loss.
    const DESIRED_DISTRIBUTION: [f64; 3] = [0.33, 0.34, 0.33];

    thread_local! {
        static WDL_STATS: RefCell<[u64; 3]> = const { RefCell::new([0; 3]) };
        static WDL_TOTAL: Cell<u64> = const { Cell::new(0) };
    }

    let idx = match wdl {
        WDL::Win => 0,
        WDL::Draw => 1,
        WDL::Loss => 2,
    };

    let stats = WDL_STATS.with_borrow_mut(|stats| {
        stats[idx] += 1;
        *stats
    });
    let total = WDL_TOTAL.with(|t| {
        let total = t.get() + 1;
        t.set(total);
        total
    });

    let frequency = stats[idx] as f64 / total as f64;

    let mut keep_rate = 0.5f64;
    if stats.iter().all(|&count| count > 0) {
        keep_rate = 1.0;
        for i in 0..3 {
            let class_frequency = stats[i] as f64 / total as f64;
            keep_rate = keep_rate.min(class_frequency / DESIRED_DISTRIBUTION[i]);
        }
    }

    let acceptance = keep_rate * DESIRED_DISTRIBUTION[idx] / frequency;
    acceptance.clamp(0., 1.)
}

fn filter(board: &Board, mv: Move, eval: i16, wdl: f32) -> bool {
    let viri_filter = loader::viribinpack::Filter {
        min_ply: 16,
        min_pieces: 4,
        max_eval: 10000,
        filter_tactical: true,
        filter_check: true,
        filter_castling: false,
        max_eval_incorrectness: 2500,
        random_fen_skipping: true,
        random_fen_skip_probability: 0.50,

        wdl_filtered: false,
        wdl_model_params_a: [0.0; 4],
        wdl_model_params_b: [0.0; 4],

        material_min: 17,
        material_max: 78,
        mom_target: 58,
        wdl_heuristic_scale: 1.5,
    };
    let wdl = match wdl {
        1.0 => WDL::Win,
        0.5 => WDL::Draw,
        0.0 => WDL::Loss,
        _ => unreachable!(),
    };
    let mut rng = rng();

    !viri_filter.should_filter(mv, eval as i32, board, wdl, &mut rng)
        && rng.random_bool(piece_count_acceptance(board))
        && rng.random_bool(wdl_acceptance(wdl))
}

fn main() {
    save_config();

    let inputs = ThreatInputs::new(BUCKET_LAYOUT);

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(inputs)
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(|_, mut weights| {
                    weights.truncate(ThreatInputs::TOTAL_SPARSE * L1_SIZE);
                    weights
                })
                .round()
                .quantise::<i8>(QA),
            SavedFormat::id("l0w")
                .transform(|_, weights| {
                    let threat_len = ThreatInputs::TOTAL_SPARSE * L1_SIZE;
                    let psq_len = 768 * L1_SIZE;
                    let (_, rest) = weights.split_at(threat_len);
                    let (shared, bucketed) = rest.split_at(psq_len);

                    bucketed.iter().enumerate().map(|(i, w)| w + shared[i % psq_len]).collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w")
                .transform(|_, mut weights| {
                    for i in weights.iter_mut() {
                        *i /= L1_SHIFT_SCALE * L1_SHIFT_SCALE;
                    }
                    weights
                })
                .round()
                .quantise::<i8>(QB)
                .transpose(),
            SavedFormat::id("l1b").round().quantise::<i32>(QC * (1 << L1_SHIFT)),
            SavedFormat::id("l2w").round().quantise::<i32>(QC).transpose(),
            SavedFormat::id("l2b").round().quantise::<i32>(QC.pow(3)),
            SavedFormat::id("l3w").round().quantise::<i32>(QC).transpose(),
            SavedFormat::id("l3b").round().quantise::<i32>(QC.pow(4)),
        ])
        .build_custom(|builder, (stm_inputs, ntm_inputs, output_buckets), target| {
            // input layer weights
            let l0 = builder.new_affine("l0", inputs.num_inputs(), L1_SIZE);
            l0.init_with_effective_input_size(20000);

            // layer stacks weights
            let l1 = builder.new_affine("l1", L1_SIZE, NUM_OUTPUT_BUCKETS * L2_SIZE);
            let l2 = builder.new_affine("l2", L2_SIZE * 2, NUM_OUTPUT_BUCKETS * L3_SIZE);
            let l3 = builder.new_affine("l3", L3_SIZE, NUM_OUTPUT_BUCKETS);

            // inference
            let ft_forward = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft_forward(stm_inputs, 0, L1_SIZE / 2) * ft_forward(stm_inputs, L1_SIZE / 2, L1_SIZE);
            let ntm_hidden = ft_forward(ntm_inputs, 0, L1_SIZE / 2) * ft_forward(ntm_inputs, L1_SIZE / 2, L1_SIZE);
            let l0_out = stm_hidden.concat(ntm_hidden);

            let l1_out = l1.forward(l0_out).select(output_buckets);
            let hl2 = l1_out.concat(l1_out.abs_pow(2.0)).crelu();

            let l2_out = l2.forward(hl2).select(output_buckets);
            let hl3 = l2_out.crelu();

            let l3_out = l3.forward(hl3).select(output_buckets);

            // loss
            let ones_l1_vec = builder.new_constant(Shape::new(1, L1_SIZE), &[1.0 / L1_SIZE as f32; L1_SIZE]);
            let l0_mean_activation = ones_l1_vec.matmul(l0_out);
            let eval_loss = l3_out.sigmoid().squared_error(target);
            let loss = eval_loss + 0.005 * l0_mean_activation;

            (l3_out, loss)
        });

    // need to account for factoriser weight magnitudes
    let l0_clip = AdamWParams { max_weight: L0_RANGE, min_weight: -L0_RANGE, ..Default::default() };
    let l1_clip = AdamWParams { max_weight: L1_RANGE, min_weight: -L1_RANGE, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", l0_clip);
    trainer.optimiser.set_params_for_weight("l1w", l1_clip);

    let settings = LocalSettings { threads: N_THREADS, test_set: None, output_directory: OUTDIR, batch_queue_size: 64 };

    let data_loader =
        loader::ViriBinpackLoader::new(DATASET_PATH, BUFFER_SIZE_MB, N_THREADS, ViriFilter::Custom(filter));

    if !CHECKPOINT_PATH.is_empty() {
        trainer.load_from_checkpoint(CHECKPOINT_PATH);
    }

    let schedule = TrainingSchedule {
        net_id: "minke".to_string(),
        eval_scale: SCALE,
        steps: TrainingSteps {
            batch_size: BATCH_SIZE,
            batches_per_superbatch: BATCHES_PER_SUPERBATCH,
            start_superbatch: START_SB,
            end_superbatch: END_SECOND_SB,
        },
        wdl_scheduler: wdl::Sequence {
            first: wdl::ConstantWDL { value: INITIAL_WDL },
            second: wdl::LinearWDL { start: INITIAL_WDL, end: FINAL_WDL },
            first_scheduler_final_superbatch: END_FIRST_SB,
        },
        lr_scheduler: lr::Warmup {
            inner: lr::LinearDecayLR { initial_lr: INITIAL_LR, final_lr: FINAL_LR, final_superbatch: END_SECOND_SB },
            warmup_batches: 1600,
        },
        save_rate: SAVE_RATE,
    };
    trainer.run(&schedule, &settings, &data_loader);

    let data_loader =
        loader::ViriBinpackLoader::new(TUNE_DATASET_PATH, BUFFER_SIZE_MB, N_THREADS, ViriFilter::Custom(filter));

    let finetune_schedule = TrainingSchedule {
        net_id: "minke".to_string(),
        eval_scale: SCALE,
        steps: TrainingSteps {
            batch_size: BATCH_SIZE,
            batches_per_superbatch: BATCHES_PER_SUPERBATCH,
            start_superbatch: END_SECOND_SB + 1,
            end_superbatch: END_FINETUNE_SB,
        },
        wdl_scheduler: wdl::ConstantWDL { value: FINETUNE_WDL },
        lr_scheduler: lr::LinearDecayLR {
            initial_lr: FINETUNE_INITIAL_LR,
            final_lr: FINETUNE_FINAL_LR,
            final_superbatch: END_FINETUNE_SB,
        },
        save_rate: SAVE_RATE,
    };
    trainer.run(&finetune_schedule, &settings, &data_loader);

    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ] {
        let eval = trainer.eval(fen);
        println!("FEN: {fen}");
        println!("EVAL: {}", SCALE * eval);
    }
}

// (taken from Raphael):
// the rest is taken from Stormphrax's training script

mod threat_inputs {
    use bullet_lib::game::{formats::bulletformat::ChessBoard, inputs};

    use montyformat::chess::{Attacks, Piece, Side};

    use crate::{offsets, threats::map_piece_threat};

    #[derive(Clone, Copy)]
    pub struct ThreatInputs {
        buckets: [usize; 64],
        total_features: usize,
    }

    impl ThreatInputs {
        pub const TOTAL_PP: usize = 96 * 95 / 2;
        pub const TOTAL_THREATS: usize = 2 * offsets::END;
        pub const TOTAL_SPARSE: usize = Self::TOTAL_PP + Self::TOTAL_THREATS;

        pub fn new(buckets: [usize; 32]) -> Self {
            let num_buckets = inputs::get_num_buckets(&buckets);

            let mut expanded = [0; 64];
            for (idx, elem) in expanded.iter_mut().enumerate() {
                *elem = buckets[(idx / 8) * 4 + [0, 1, 2, 3, 3, 2, 1, 0][idx % 8]];
            }

            let total_features = Self::TOTAL_SPARSE + 768 * num_buckets + 768;

            Self { buckets: expanded, total_features }
        }
    }

    impl Default for ThreatInputs {
        fn default() -> Self {
            let total_features = Self::TOTAL_SPARSE + 768 + 768;
            Self { buckets: [0; 64], total_features }
        }
    }

    impl inputs::SparseInputType for ThreatInputs {
        type RequiredDataType = ChessBoard;

        fn num_inputs(&self) -> usize {
            self.total_features
        }

        fn max_active(&self) -> usize {
            128 + 128 + 64
        }

        fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
            let get = |ksq| (if ksq % 8 > 3 { 7 } else { 0 }, 768 * self.buckets[usize::from(ksq)]);
            let (stm_flip, stm_bucket) = get(pos.our_ksq());
            let (ntm_flip, ntm_bucket) = get(pos.opp_ksq());

            #[rustfmt::skip]
            inputs::Chess768.map_features(pos, |stm, ntm| {
                f(
                    ThreatInputs::TOTAL_SPARSE + stm ^ stm_flip,
                    ThreatInputs::TOTAL_SPARSE + ntm ^ ntm_flip,
                );
                f(
                    ThreatInputs::TOTAL_SPARSE + 768 + stm_bucket + (stm ^ stm_flip),
                    ThreatInputs::TOTAL_SPARSE + 768 + ntm_bucket + (ntm ^ ntm_flip),
                );
            });

            let mut bbs = [0; 8];
            for (pc, sq) in pos.into_iter() {
                let pt = 2 + usize::from(pc & 7);
                let c = usize::from(pc & 8 > 0);
                let bit = 1 << sq;
                bbs[c] |= bit;
                bbs[pt] |= bit;
            }

            let mut stm_count = 0;
            let mut stm_feats = [0; 256];
            map_threat_features(bbs, |stm| {
                stm_feats[stm_count] = stm;
                stm_count += 1;
            });
            map_pp_features(bbs, |stm| {
                stm_feats[stm_count] = ThreatInputs::TOTAL_THREATS + stm;
                stm_count += 1;
            });

            bbs.swap(0, 1);
            for bb in &mut bbs {
                *bb = bb.swap_bytes();
            }

            let mut ntm_count = 0;
            let mut ntm_feats = [0; 256];
            map_threat_features(bbs, |ntm| {
                ntm_feats[ntm_count] = ntm;
                ntm_count += 1;
            });
            map_pp_features(bbs, |ntm| {
                ntm_feats[ntm_count] = ThreatInputs::TOTAL_THREATS + ntm;
                ntm_count += 1;
            });

            assert_eq!(stm_count, ntm_count);

            for (&stm, &ntm) in stm_feats.iter().zip(ntm_feats.iter()).take(stm_count) {
                f(stm, ntm);
            }
        }

        fn shorthand(&self) -> String {
            todo!();
        }

        fn description(&self) -> String {
            todo!();
        }
    }

    fn map_bb<F: FnMut(usize)>(mut bb: u64, mut f: F) {
        while bb > 0 {
            let sq = bb.trailing_zeros() as usize;
            f(sq);
            bb &= bb - 1;
        }
    }

    fn flip_horizontal(mut bb: u64) -> u64 {
        const K1: u64 = 0x5555555555555555;
        const K2: u64 = 0x3333333333333333;
        const K4: u64 = 0x0f0f0f0f0f0f0f0f;
        bb = ((bb >> 1) & K1) | ((bb & K1) << 1);
        bb = ((bb >> 2) & K2) | ((bb & K2) << 2);
        ((bb >> 4) & K4) | ((bb & K4) << 4)
    }

    fn orient_bbs(mut bbs: [u64; 8]) -> [u64; 8] {
        // horiontal mirror
        let ksq = (bbs[0] & bbs[Piece::KING]).trailing_zeros();
        if ksq % 8 > 3 {
            for bb in bbs.iter_mut() {
                *bb = flip_horizontal(*bb);
            }
        }

        bbs
    }

    fn pp_mask(sq: usize) -> u64 {
        let file = sq % 8;
        let mut files = 1u64 << file;
        if file > 0 {
            files |= 1 << (file - 1);
        }
        if file < 7 {
            files |= 1 << (file + 1);
        }
        files * 0x0101_0101_0101_0101
    }

    fn pp_pawn_id(sq: usize, enemy: bool) -> usize {
        usize::from(enemy) * 48 + sq - 8
    }

    fn pp_feature_index(a: usize, b: usize) -> usize {
        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
        hi * (hi - 1) / 2 + lo
    }

    fn map_pp_features<F: FnMut(usize)>(bbs: [u64; 8], mut f: F) {
        let bbs = orient_bbs(bbs);
        let our = bbs[0] & bbs[Piece::PAWN];
        let their = bbs[1] & bbs[Piece::PAWN];

        let mut our_rest = our;
        map_bb(our, |a| {
            our_rest &= our_rest - 1;
            let mask = pp_mask(a);
            map_bb(our_rest & mask, |b| {
                f(pp_feature_index(pp_pawn_id(a, false), pp_pawn_id(b, false)));
            });
            map_bb(their & mask, |b| {
                f(pp_feature_index(pp_pawn_id(a, false), pp_pawn_id(b, true)));
            });
        });

        let mut their_rest = their;
        map_bb(their, |a| {
            their_rest &= their_rest - 1;
            let mask = pp_mask(a);
            map_bb(their_rest & mask, |b| {
                f(pp_feature_index(pp_pawn_id(a, true), pp_pawn_id(b, true)));
            });
        });
    }

    fn map_threat_features<F: FnMut(usize)>(bbs: [u64; 8], mut f: F) {
        let bbs = orient_bbs(bbs);

        let mut pieces = [13; 64];
        for side in [Side::WHITE, Side::BLACK] {
            for piece in Piece::PAWN..=Piece::KING {
                let pc = 6 * side + piece - 2;
                map_bb(bbs[side] & bbs[piece], |sq| pieces[sq] = pc);
            }
        }

        let occ = bbs[0] | bbs[1];

        for side in [Side::WHITE, Side::BLACK] {
            let side_offset = offsets::END * side;
            let opps = bbs[side ^ 1];

            for piece in Piece::PAWN..Piece::KING {
                map_bb(bbs[side] & bbs[piece], |sq| {
                    let threats = match piece {
                        Piece::PAWN => Attacks::pawn(sq, side),
                        Piece::KNIGHT => Attacks::knight(sq),
                        Piece::BISHOP => Attacks::bishop(sq, occ),
                        Piece::ROOK => Attacks::rook(sq, occ),
                        Piece::QUEEN => Attacks::queen(sq, occ),
                        _ => unreachable!(),
                    } & occ;

                    map_bb(threats, |dest| {
                        let enemy = (1 << dest) & opps > 0;
                        if let Some(idx) = map_piece_threat(piece, sq, dest, pieces[dest], enemy) {
                            f(side_offset + idx);
                        }
                    });
                });
            }
        }
    }
}

mod threats {
    use montyformat::chess::Piece;

    use crate::{attacks, indices, offsets};

    pub fn map_piece_threat(piece: usize, src: usize, dest: usize, target: usize, enemy: bool) -> Option<usize> {
        match piece {
            Piece::PAWN => map_pawn_threat(src, dest, target, enemy),
            Piece::KNIGHT => map_knight_threat(src, dest, target),
            Piece::BISHOP => map_bishop_threat(src, dest, target),
            Piece::ROOK => map_rook_threat(src, dest, target),
            Piece::QUEEN => map_queen_threat(src, dest, target),
            Piece::KING => panic!(),
            _ => unreachable!(),
        }
    }

    fn below(src: usize, dest: usize, table: &[u64; 64]) -> usize {
        (table[src] & ((1 << dest) - 1)).count_ones() as usize
    }

    const fn offset_mapping<const N: usize>(a: [usize; N]) -> [usize; 12] {
        let mut res = [usize::MAX; 12];

        let mut i = 0;
        while i < N {
            res[a[i] - 2] = i;
            res[a[i] + 4] = i + N;
            i += 1;
        }

        res
    }

    fn target_is(target: usize, piece: usize) -> bool {
        target % 6 == piece - 2
    }

    fn map_pawn_threat(src: usize, dest: usize, target: usize, _enemy: bool) -> Option<usize> {
        const MAP: [usize; 12] = offset_mapping([Piece::KNIGHT, Piece::ROOK]);

        if MAP[target] == usize::MAX {
            return None;
        }

        let id = if dest.abs_diff(src) == [9, 7][(dest > src) as usize] { 0 } else { 1 };
        let attack = 2 * (src % 8) + id - 1;
        let threat = offsets::PAWN + MAP[target] * indices::PAWN + (src / 8 - 1) * 14 + attack;
        Some(threat)
    }

    fn map_knight_threat(src: usize, dest: usize, target: usize) -> Option<usize> {
        const MAP: [usize; 12] = offset_mapping([Piece::PAWN, Piece::KNIGHT, Piece::BISHOP, Piece::ROOK, Piece::QUEEN]);

        if MAP[target] == usize::MAX || dest > src && target_is(target, Piece::KNIGHT) {
            return None;
        }

        let idx = indices::KNIGHT[src] + below(src, dest, &attacks::KNIGHT);
        let threat = offsets::KNIGHT + MAP[target] * indices::KNIGHT[64] + idx;
        Some(threat)
    }

    fn map_bishop_threat(src: usize, dest: usize, target: usize) -> Option<usize> {
        const MAP: [usize; 12] = offset_mapping([Piece::PAWN, Piece::KNIGHT, Piece::BISHOP, Piece::ROOK]);

        if MAP[target] == usize::MAX || dest > src && target_is(target, Piece::BISHOP) {
            return None;
        }

        let idx = indices::BISHOP[src] + below(src, dest, &attacks::BISHOP);
        let threat = offsets::BISHOP + MAP[target] * indices::BISHOP[64] + idx;
        Some(threat)
    }

    fn map_rook_threat(src: usize, dest: usize, target: usize) -> Option<usize> {
        const MAP: [usize; 12] = offset_mapping([Piece::PAWN, Piece::KNIGHT, Piece::BISHOP, Piece::ROOK]);

        if MAP[target] == usize::MAX || dest > src && target_is(target, Piece::ROOK) {
            return None;
        }

        let idx = indices::ROOK[src] + below(src, dest, &attacks::ROOK);
        let threat = offsets::ROOK + MAP[target] * indices::ROOK[64] + idx;
        Some(threat)
    }

    fn map_queen_threat(src: usize, dest: usize, target: usize) -> Option<usize> {
        const MAP: [usize; 12] = offset_mapping([Piece::PAWN, Piece::KNIGHT, Piece::BISHOP, Piece::ROOK, Piece::QUEEN]);

        if MAP[target] == usize::MAX || dest > src && target_is(target, Piece::QUEEN) {
            return None;
        }

        let idx = indices::QUEEN[src] + below(src, dest, &attacks::QUEEN);
        let threat = offsets::QUEEN + MAP[target] * indices::QUEEN[64] + idx;
        Some(threat)
    }
}

mod offsets {
    use super::indices;

    pub const PAWN: usize = 0;
    pub const KNIGHT: usize = PAWN + 4 * indices::PAWN;
    pub const BISHOP: usize = KNIGHT + 10 * indices::KNIGHT[64];
    pub const ROOK: usize = BISHOP + 8 * indices::BISHOP[64];
    pub const QUEEN: usize = ROOK + 8 * indices::ROOK[64];
    pub const END: usize = QUEEN + 10 * indices::QUEEN[64];

    const _: () = assert!(END == 29904);
    const _: () = assert!(2 * END == 59808);
}

mod indices {
    use super::attacks;

    macro_rules! init_add_assign {
        (|$sq:ident, $init:expr, $size:literal | $($rest:tt)+) => {{
            let mut $sq = 0;
            let mut res = [{$($rest)+}; $size + 1];
            let mut val = $init;
            while $sq < $size {
                res[$sq] = val;
                val += {$($rest)+};
                $sq += 1;
            }

            res[$size] = val;

            res
        }};
    }

    pub const PAWN: usize = 84;
    pub const KNIGHT: [usize; 65] = init_add_assign!(|sq, 0, 64| attacks::KNIGHT[sq].count_ones() as usize);
    pub const BISHOP: [usize; 65] = init_add_assign!(|sq, 0, 64| attacks::BISHOP[sq].count_ones() as usize);
    pub const ROOK: [usize; 65] = init_add_assign!(|sq, 0, 64| attacks::ROOK[sq].count_ones() as usize);
    pub const QUEEN: [usize; 65] = init_add_assign!(|sq, 0, 64| attacks::QUEEN[sq].count_ones() as usize);
}

mod attacks {
    macro_rules! init {
        (|$sq:ident, $size:literal | $($rest:tt)+) => {{
            let mut $sq = 0;
            let mut res = [{$($rest)+}; $size];
            while $sq < $size {
                res[$sq] = {$($rest)+};
                $sq += 1;
            }
            res
        }};
    }

    const A: u64 = 0x0101_0101_0101_0101;

    const DIAGS: [u64; 15] = [
        0x0100_0000_0000_0000,
        0x0201_0000_0000_0000,
        0x0402_0100_0000_0000,
        0x0804_0201_0000_0000,
        0x1008_0402_0100_0000,
        0x2010_0804_0201_0000,
        0x4020_1008_0402_0100,
        0x8040_2010_0804_0201,
        0x0080_4020_1008_0402,
        0x0000_8040_2010_0804,
        0x0000_0080_4020_1008,
        0x0000_0000_8040_2010,
        0x0000_0000_0080_4020,
        0x0000_0000_0000_8040,
        0x0000_0000_0000_0080,
    ];

    pub const KNIGHT: [u64; 64] = init!(|sq, 64| {
        let n = 1 << sq;
        let h1 = ((n >> 1) & 0x7f7f_7f7f_7f7f_7f7f) | ((n << 1) & 0xfefe_fefe_fefe_fefe);
        let h2 = ((n >> 2) & 0x3f3f_3f3f_3f3f_3f3f) | ((n << 2) & 0xfcfc_fcfc_fcfc_fcfc);
        (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8)
    });

    pub const BISHOP: [u64; 64] = init!(|sq, 64| {
        let rank = sq / 8;
        let file = sq % 8;
        DIAGS[file + rank].swap_bytes() ^ DIAGS[7 + file - rank]
    });

    pub const ROOK: [u64; 64] = init!(|sq, 64| {
        let rank = sq / 8;
        let file = sq % 8;
        (0xFF << (rank * 8)) ^ (A << file)
    });

    pub const QUEEN: [u64; 64] = init!(|sq, 64| BISHOP[sq] | ROOK[sq]);
}
