//! mus_engine: motor de Mus en Rust. Ver `state.rs` para la codificación de acciones.

pub mod bots;
pub mod cards;
pub mod eval;
pub mod hands;
pub mod obs;
pub mod rl;
pub mod rng;
pub mod state;
pub mod vecenv;

pub use state::{Action, Fase, MusState, NUM_ACTIONS};

#[cfg(feature = "python")]
mod py {
    use crate::cards::{card_name as rs_card_name, Hand};
    use crate::hands::hand_class;
    use crate::obs;
    use crate::{bots, eval, rl, vecenv};
    use pyo3::types::PyBytes;
    use crate::hands::SENAS;
    use crate::state::{self, Action, Config, MusState, NUM_ACTIONS};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use std::time::Instant;

    fn to_deal(hands: Vec<Vec<u8>>) -> PyResult<[Hand; 4]> {
        if hands.len() != 4 || hands.iter().any(|h| h.len() != 4) {
            return Err(PyValueError::new_err("se esperan 4 manos de 4 cartas"));
        }
        let mut d = [[0u8; 4]; 4];
        for (i, h) in hands.iter().enumerate() {
            d[i].copy_from_slice(h);
        }
        Ok(d)
    }

    /// Estado completo (con información oculta) de una partida de mus.
    #[pyclass(name = "MusState", module = "mus_engine")]
    #[derive(Clone)]
    pub struct PyMusState {
        inner: MusState,
    }

    #[pymethods]
    impl PyMusState {
        #[new]
        #[pyo3(signature = (mejor_de=3, seed=0, mano=None, corrida=None, deal=None, senas=true, p_pillar=0.2))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            mejor_de: u8,
            seed: u64,
            mano: Option<u8>,
            corrida: Option<bool>,
            deal: Option<Vec<Vec<u8>>>,
            senas: bool,
            p_pillar: f32,
        ) -> PyResult<Self> {
            let deal = deal.map(to_deal).transpose()?;
            let cfg = Config { mejor_de, senas, p_pillar };
            MusState::with_config(cfg, seed, mano, corrida, deal)
                .map(|inner| PyMusState { inner })
                .map_err(PyValueError::new_err)
        }

        /// Máscara de acciones del espacio de aprendizaje (longitud RL_NUM_ACTIONS).
        fn rl_legal_mask(&self) -> Vec<bool> {
            let m = rl::rl_legal_mask(&self.inner);
            (0..rl::RL_NUM_ACTIONS).map(|i| m & (1u64 << i) != 0).collect()
        }

        /// Aplica una acción del espacio de aprendizaje (índice 0..RL_NUM_ACTIONS).
        fn apply_rl(&mut self, a: usize) -> PyResult<()> {
            if a >= rl::RL_NUM_ACTIONS {
                return Err(PyValueError::new_err("acción RL fuera de rango"));
            }
            self.inner.apply(rl::rl_to_engine(a)).map_err(PyValueError::new_err)
        }

        fn legal_actions(&self) -> Vec<u16> {
            self.inner.legal_actions()
        }

        /// Máscara booleana de longitud NUM_ACTIONS.
        fn legal_mask(&self) -> Vec<bool> {
            let m = self.inner.legal_mask();
            (0..NUM_ACTIONS).map(|i| m & (1u128 << i) != 0).collect()
        }

        fn apply(&mut self, action: u16) -> PyResult<()> {
            self.inner.apply(action).map_err(PyValueError::new_err)
        }

        fn force_deal(&mut self, hands: Vec<Vec<u8>>) -> PyResult<()> {
            let d = to_deal(hands)?;
            self.inner.force_deal(d).map_err(PyValueError::new_err)
        }

        fn force_draws(&mut self, cards: Vec<u8>) {
            self.inner.force_draws(&cards);
        }

        fn clone(&self) -> Self {
            self.clone_state()
        }

        fn hand_class(&self, seat: usize) -> u16 {
            hand_class(&self.inner.cartas[seat])
        }

        /// Lo que ve el asiento `seat`: dict con `flat` (OBS_DIM floats), `tokens`
        /// (MAX_TOKENS listas de TOKEN_DIM floats), `n_tokens` y `hand_class`.
        fn observation<'py>(&self, py: Python<'py>, seat: u8) -> PyResult<Bound<'py, PyDict>> {
            if seat > 3 {
                return Err(PyValueError::new_err("seat debe estar en 0..4"));
            }
            let o = obs::encode(&self.inner, seat);
            let d = PyDict::new(py);
            d.set_item("flat", o.flat)?;
            let toks: Vec<Vec<f32>> = o.tokens.chunks(obs::TOKEN_DIM).map(|c| c.to_vec()).collect();
            d.set_item("tokens", toks)?;
            d.set_item("n_tokens", o.n_tokens)?;
            d.set_item("hand_class", o.hand_class)?;
            Ok(d)
        }

        #[getter]
        fn fase(&self) -> &'static str {
            self.inner.fase.name()
        }
        #[getter]
        fn senas(&self) -> bool {
            self.inner.senas
        }
        #[getter]
        fn turno(&self) -> Option<u8> {
            self.inner.turno
        }
        #[getter]
        fn mano(&self) -> u8 {
            self.inner.mano
        }
        #[getter]
        fn corrida(&self) -> bool {
            self.inner.corrida
        }
        #[getter]
        fn numero_mano(&self) -> u32 {
            self.inner.numero_mano
        }
        #[getter]
        fn tantos(&self) -> (u8, u8) {
            (self.inner.tantos[0], self.inner.tantos[1])
        }
        #[getter]
        fn vacas(&self) -> (u8, u8) {
            (self.inner.vacas[0], self.inner.vacas[1])
        }
        #[getter]
        fn ganador(&self) -> Option<u8> {
            self.inner.ganador
        }
        #[getter]
        fn lance(&self) -> Option<&'static str> {
            self.inner.lance.map(|l| l.name())
        }
        #[getter]
        fn cartas(&self) -> Vec<Vec<u16>> {
            // u16 y no u8: pyo3 convierte Vec<u8> en `bytes`
            self.inner.cartas.iter().map(|h| h.iter().map(|&c| c as u16).collect()).collect()
        }
        #[getter]
        fn manos_terminadas(&self) -> u32 {
            self.inner.manos_terminadas
        }
        #[getter]
        fn is_terminal(&self) -> bool {
            self.inner.is_terminal()
        }
        /// Cobros de la última mano terminada: (pareja, tantos, lance).
        #[getter]
        fn ultima_mano_cobros(&self) -> Vec<(u8, u8, &'static str)> {
            self.inner
                .ultima_mano_cobros
                .iter()
                .map(|c| (c.pareja, c.tantos, c.lance.name()))
                .collect()
        }

        fn __repr__(&self) -> String {
            let s = &self.inner;
            format!(
                "MusState(fase={}, turno={:?}, mano={}, tantos={:?}, vacas={:?}, lance={:?})",
                s.fase.name(),
                s.turno,
                s.mano,
                s.tantos,
                s.vacas,
                s.lance.map(|l| l.name())
            )
        }
    }

    impl PyMusState {
        fn clone_state(&self) -> Self {
            PyMusState { inner: self.inner.clone() }
        }
    }

    #[pyfunction]
    fn action_name(id: u16) -> PyResult<String> {
        Action::from_id(id)
            .map(|a| a.name())
            .ok_or_else(|| PyValueError::new_err("id de acción fuera de rango"))
    }

    #[pyfunction]
    fn card_name(c: u8) -> String {
        rs_card_name(c)
    }

    /// Juega partidas completas con una política aleatoria sesgada, sin salir de Rust.
    /// Devuelve (manos, decisiones, segundos).
    #[pyfunction]
    #[pyo3(signature = (n_games, seed=0, mejor_de=3))]
    fn bench_random(py: Python<'_>, n_games: u32, seed: u64, mejor_de: u8) -> (u64, u64, f64) {
        py.allow_threads(|| {
            let t = Instant::now();
            let (m, d) = state::bench_random(n_games, seed, mejor_de);
            (m, d, t.elapsed().as_secs_f64())
        })
    }

    /// Probabilidad de que la pareja gane el lance (0 grande, 1 chica, 2 pares, 3 juego, 4 punto)
    /// con esta clase de mano y posición respecto a la mano (0 = mano), sin saber nada más.
    /// En pares/juego/punto, condicionada a que el lance se juegue con apuestas.
    #[pyfunction]
    fn equidad(clase: usize, pos: usize, lance: usize) -> PyResult<f32> {
        if clase >= 330 || pos > 3 || lance > 4 {
            return Err(PyValueError::new_err("clase 0..330, pos 0..4, lance 0..5"));
        }
        let t = bots::tables();
        let d = bots::DESCONOCIDA;
        Ok(match lance {
            0 => t.grande[clase][pos][d],
            1 => t.chica[clase][pos][d],
            2 => t.pares_cond[clase][pos][d],
            3 => t.juego_cond[clase][pos][d],
            _ => t.punto_cond[clase][pos][d],
        })
    }

    /// Acción que elegiría el bot `name` en el estado actual (para el jugador en turno).
    #[pyfunction]
    #[pyo3(signature = (state, name="heuristico", seed=0))]
    fn bot_action(state: &PyMusState, name: &str, seed: u64) -> PyResult<u16> {
        if state.inner.is_terminal() {
            return Err(PyValueError::new_err("la partida ha terminado"));
        }
        let mut bot = bots::make_bot(name, seed).map_err(PyValueError::new_err)?;
        Ok(bot.act(&state.inner))
    }

    /// Enfrentamiento duplicado entre dos bots. Devuelve un dict con el resultado desde A.
    #[pyfunction]
    #[pyo3(signature = (a, b, n_parejas=1000, seed=0, mejor_de=3, senas=true, p_pillar=0.2, hilos=0))]
    #[allow(clippy::too_many_arguments)]
    fn duplicate_match<'py>(
        py: Python<'py>,
        a: &str,
        b: &str,
        n_parejas: u64,
        seed: u64,
        mejor_de: u8,
        senas: bool,
        p_pillar: f32,
        hilos: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cfg = Config { mejor_de, senas, p_pillar };
        let t = Instant::now();
        let r = py
            .allow_threads(|| eval::duplicate_match(a, b, n_parejas, seed, cfg, hilos))
            .map_err(PyValueError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("a", a)?;
        d.set_item("b", b)?;
        d.set_item("win_rate", r.win_rate())?;
        d.set_item("ci95", r.ci95())?;
        d.set_item("parejas", r.parejas)?;
        d.set_item("partidas", r.partidas)?;
        d.set_item("victorias_a", r.victorias_a)?;
        d.set_item("manos", r.manos)?;
        d.set_item("tantos_por_mano", r.tantos_por_mano())?;
        d.set_item("vacas", (r.vacas_a, r.vacas_b))?;
        d.set_item("segundos", t.elapsed().as_secs_f64())?;
        Ok(d)
    }

    /// Entorno por lotes para entrenar (ver engine/src/vecenv.rs).
    #[pyclass(name = "VecEnv", module = "mus_engine", unsendable)]
    pub struct PyVecEnv {
        inner: vecenv::VecEnv,
    }

    fn bytes_f32<'py>(py: Python<'py>, v: &[f32]) -> Bound<'py, PyBytes> {
        PyBytes::new(py, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }
    fn bytes_i64<'py>(py: Python<'py>, v: &[i64]) -> Bound<'py, PyBytes> {
        PyBytes::new(py, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) })
    }

    fn batch_dict<'py>(py: Python<'py>, b: vecenv::Batch) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("obs", bytes_f32(py, &b.obs))?;
        d.set_item("tokens", bytes_f32(py, &b.tokens))?;
        d.set_item("ntok", bytes_i64(py, &b.ntok))?;
        d.set_item("hand", bytes_i64(py, &b.hand))?;
        d.set_item("oracle", bytes_i64(py, &b.oracle))?;
        d.set_item("mask", PyBytes::new(py, &b.mask))?;
        d.set_item("seat", bytes_i64(py, &b.seat))?;
        d.set_item("reward_prev", bytes_f32(py, &b.reward_prev))?;
        d.set_item("done", PyBytes::new(py, &b.done))?;
        d.set_item("final_rew", bytes_f32(py, &b.final_rew))?;
        d.set_item("winner", bytes_i64(py, &b.winner))?;
        d.set_item("learner_team", bytes_i64(py, &b.learner_team))?;
        d.set_item("active", PyBytes::new(py, &b.active))?;
        d.set_item("teacher", bytes_i64(py, &b.teacher))?;
        d.set_item("rival", PyBytes::new(py, &b.rival))?;
        Ok(d)
    }

    #[pymethods]
    impl PyVecEnv {
        /// `pool`: lista de (rival, peso); "self" = self-play.
        #[new]
        #[pyo3(signature = (n, pool=vec![("self".to_string(), 1.0)], seed=0, mejor_de=3, senas=true, p_pillar=0.2))]
        fn new(n: usize, pool: Vec<(String, f32)>, seed: u64, mejor_de: u8, senas: bool, p_pillar: f32) -> PyResult<Self> {
            let cfg = Config { mejor_de, senas, p_pillar };
            vecenv::VecEnv::new(n, cfg, pool, seed).map(|inner| PyVecEnv { inner }).map_err(PyValueError::new_err)
        }

        fn __len__(&self) -> usize {
            self.inner.len()
        }

        fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let b = self.inner.reset();
            batch_dict(py, b)
        }

        fn step<'py>(&mut self, py: Python<'py>, actions: Vec<i64>) -> PyResult<Bound<'py, PyDict>> {
            let b = self.inner.step(&actions).map_err(PyValueError::new_err)?;
            batch_dict(py, b)
        }

        fn reset_eval(&mut self, seeds: Vec<u64>, teams: Vec<u8>, opponent: &str) -> PyResult<()> {
            self.inner.reset_eval(&seeds, &teams, opponent).map_err(PyValueError::new_err)
        }

        /// Calcula en cada estado la acción que haría el heurístico (clave "teacher").
        #[pyo3(signature = (on=true, seed=0))]
        fn set_teacher(&mut self, on: bool, seed: u64) {
            self.inner.set_teacher(on, seed);
        }

        fn eval_results(&self) -> Vec<(i64, i64)> {
            self.inner.eval_results()
        }
    }

    #[pymodule]
    fn mus_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyVecEnv>()?;
        m.add_function(wrap_pyfunction!(bot_action, m)?)?;
        m.add_function(wrap_pyfunction!(equidad, m)?)?;
        m.add("OBS_DIM_V1", obs::OBS_DIM_V1)?;
        m.add_function(wrap_pyfunction!(duplicate_match, m)?)?;
        m.add("BOT_NAMES", bots::BOT_NAMES.to_vec())?;
        m.add("RL_NUM_ACTIONS", rl::RL_NUM_ACTIONS)?;
        m.add("RL_TO_ENGINE", rl::RL_TO_ENGINE.to_vec())?;
        m.add("RL_ACTION_NAMES", (0..rl::RL_NUM_ACTIONS).map(rl::rl_action_name).collect::<Vec<_>>())?;
        m.add_class::<PyMusState>()?;
        m.add_function(wrap_pyfunction!(action_name, m)?)?;
        m.add_function(wrap_pyfunction!(card_name, m)?)?;
        m.add_function(wrap_pyfunction!(bench_random, m)?)?;
        m.add("NUM_ACTIONS", NUM_ACTIONS)?;
        m.add("OBS_DIM", obs::OBS_DIM)?;
        m.add("MAX_TOKENS", obs::MAX_TOKENS)?;
        m.add("TOKEN_DIM", obs::TOKEN_DIM)?;
        m.add("OBS_LAYOUT", obs::OBS_LAYOUT.to_vec())?;
        m.add("SENAS", SENAS.to_vec())?;
        Ok(())
    }
}
