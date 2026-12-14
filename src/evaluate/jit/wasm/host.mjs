// The JavaScript host of Symbolica's WebAssembly JIT: it instantiates the modules that
// symjit-wasm generates for evaluators and evaluates them on data in the memory of the Symbolica
// WebAssembly instance. A module that calls registered implementations of external functions
// (Rust closures, symjit-wasm's sliced functions) is "shared": it runs in the memory of the
// Symbolica instance and calls the closures through its function table.
//
// This file is shared by the hosts of Symbolica's WebAssembly builds:
//  * wasm-bindgen (wasm32-unknown-unknown, feature `wasm_jit_bindgen`) imports it as an ES
//    module and calls the exports at the end of the file;
//  * other hosts (emscripten, see host/emscripten.rs and host/emscripten.js) embed the text
//    with `include_str!` and evaluate only the part before the marker line of the ES module
//    interface (`host::JS_MODULE_INTERFACE_MARKER` in Rust), which is the single function
//    declaration `createSymbolicaJIT`: `eval("(" + core + ")")` yields the function.
//
// `createSymbolicaJIT(env)` takes the Symbolica instance as
//   env.f64()  -> a Float64Array over its whole memory (current: refreshed after growth),
//   env.u8()   -> a Uint8Array over its whole memory (current),
//   env.memory -> its WebAssembly.Memory,
//   env.table  -> its function table (WebAssembly.Table),
// and returns { instantiate, evaluate, release, lastError } (see below). Errors are returned
// as status codes and described by lastError(). The only exception that a function lets
// escape is one in a shared module: it may have unwound through Rust frames of a closure (for
// example the trap of a panic with panic=abort), so the Rust state cannot be trusted and
// `evaluate` passes the exception on to its caller, as if the glue were not there.
//
// The math functions (MATH) are copied from js/symjit.mjs of symjit-wasm 0.4.0:
//
// MIT License
// Copyright (c) 2025 siravan
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software
// and associated documentation files (the "Software"), to deal in the Software without
// restriction, including without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
// BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

function createSymbolicaJIT(env) {
    "use strict";

    // ---- math functions, by symjit name: js/symjit.mjs of symjit-wasm 0.4.0, verbatim ----
    // The math functions follow the crate's bytecode interpreter (`rust/code.rs`), operation by
    // operation, so that a module computes what the interpreter computes up to the host's
    // elementary functions (JavaScript's Math is not Rust's): complex functions are num_complex
    // 0.4.6's formulas with symjit's own tan, tanh and reciprocals; erf, erfc, gamma, loggamma, Si,
    // Ci, Shi and Chi are Cephes' (the Rust port symjit uses, spec_math 0.1.6, src/cephes64;
    // MIT OR Apache-2.0; Cephes Math Library, copyright 1984-1992 Stephen L. Moshier).

    const signbit = (x) => x < 0 || Object.is(x, -0);
    const copysign = (x, y) => (signbit(y) ? -Math.abs(x) : Math.abs(x));

    /****************************** Cephes ******************************/

    const MACHEP = 1.11022302462515654042e-16;
    const MAXLOG = 7.09782712893383996732e2;
    const EULER = 0.577215664901532860606512090082402431;

    // coef[0..=n], and with the leading coefficient 1 implied
    function polevl(x, coef, n) {
        let ans = coef[0];
        for (let i = 1; i <= n; i++) ans = ans * x + coef[i];
        return ans;
    }

    function p1evl(x, coef, n) {
        let ans = x + coef[0];
        for (let i = 1; i < n; i++) ans = ans * x + coef[i];
        return ans;
    }

    function chbevl(x, array, n) {
        let b0 = array[0], b1 = 0, b2 = 0;
        for (let i = 1; i < n; i++) {
            b2 = b1;
            b1 = b0;
            b0 = x * b1 - b2 + array[i];
        }
        return 0.5 * (b0 - b2);
    }

    // ndtr.rs
    const ERFC_P = [2.46196981473530512524e-10, 5.64189564831068821977e-1, 7.46321056442269912687e0,
        4.86371970985681366614e1, 1.96520832956077098242e2, 5.26445194995477358631e2,
        9.34528527171957607540e2, 1.02755188689515710272e3, 5.57535335369399327526e2];
    const ERFC_Q = [1.32281951154744992508e1, 8.67072140885989742329e1, 3.54937778887819891062e2,
        9.75708501743205489753e2, 1.82390916687909736289e3, 2.24633760818710981792e3,
        1.65666309194161350182e3, 5.57535340817727675546e2];
    const ERFC_R = [5.64189583547755073984e-1, 1.27536670759978104416e0, 5.01905042251180477414e0,
        6.16021097993053585195e0, 7.40974269950448939160e0, 2.97886665372100240670e0];
    const ERFC_S = [2.26052863220117276590e0, 9.39603524938001434673e0, 1.20489539808096656605e1,
        1.70814450747565897222e1, 9.60896809063285878198e0, 3.36907645100081516050e0];
    const ERF_T = [9.60497373987051638749e0, 9.00260197203842689217e1, 2.23200534594684319226e3,
        7.00332514112805075473e3, 5.55923013010394962768e4];
    const ERF_U = [3.35617141647503099647e1, 5.21357949780152679795e2, 4.59432382970980127987e3,
        2.26290000613890934246e4, 4.92673942608635921086e4];

    function erfc(a) {
        if (Number.isNaN(a)) return NaN;
        const x = Math.abs(a);
        if (x < 1.0) return 1.0 - erf(a);
        let z = -a * a;
        if (z < -MAXLOG) return a < 0 ? 2.0 : 0.0;
        z = Math.exp(z);
        const [p, q] = x < 8.0
            ? [polevl(x, ERFC_P, 8), p1evl(x, ERFC_Q, 8)]
            : [polevl(x, ERFC_R, 5), p1evl(x, ERFC_S, 6)];
        let y = (z * p) / q;
        if (a < 0) y = 2.0 - y;
        if (y !== 0) return y;
        return a < 0 ? 2.0 : 0.0;
    }

    function erf(x) {
        if (Number.isNaN(x)) return NaN;
        if (x < 0) return -erf(-x);
        if (x > 1.0) return 1.0 - erfc(x);
        const z = x * x;
        return (x * polevl(z, ERF_T, 4)) / p1evl(z, ERF_U, 5);
    }

    // gamma.rs
    const GAMMA_P = [1.60119522476751861407e-4, 1.19135147006586384913e-3, 1.04213797561761569935e-2,
        4.76367800457137231464e-2, 2.07448227648435975150e-1, 4.94214826801497100753e-1,
        9.99999999999999996796e-1];
    const GAMMA_Q = [-2.31581873324120129819e-5, 5.39605580493303397842e-4, -4.45641913851797240494e-3,
        1.18139785222060435552e-2, 3.58236398605498653373e-2, -2.34591795718243348568e-1,
        7.14304917030273074085e-2, 1.00000000000000000320e0];
    const MAXGAM = 171.624376956302725;
    const LOGPI = 1.14472988584940017414;
    const STIR = [7.87311395793093628397e-4, -2.29549961613378126380e-4, -2.68132617805781232825e-3,
        3.47222221605458667310e-3, 8.33333333333482257126e-2];
    const MAXSTIR = 143.01608;
    const SQTPI = 2.50662827463100050242e0;

    function stirf(x) {
        if (x >= MAXGAM) return Infinity;
        let w = 1.0 / x;
        w = 1.0 + w * polevl(w, STIR, 4);
        let y = Math.exp(x);
        if (x > MAXSTIR) {
            const v = Math.pow(x, 0.5 * x - 0.25);
            y = v * (v / y);
        } else {
            y = Math.pow(x, x - 0.5) / y;
        }
        return SQTPI * y * w;
    }

    function gamma(x) {
        let sgngam = 1;
        if (x === Infinity || x === -Infinity) return x > 0 ? x : NaN;
        const q = Math.abs(x);
        if (q > 33.0) {
            let z;
            if (x < 0) {
                let p = Math.floor(q);
                if (p === q) return NaN;
                if (p % 2 === 0) sgngam = -1;
                z = q - p;
                if (z > 0.5) {
                    p += 1.0;
                    z = q - p;
                }
                z = q * Math.sin(Math.PI * z);
                if (z === 0) return sgngam * Infinity;
                z = Math.abs(z);
                z = Math.PI / (z * stirf(q));
            } else {
                z = stirf(x);
            }
            return sgngam * z;
        }
        let z = 1.0;
        while (x >= 3.0) {
            x -= 1.0;
            z *= x;
        }
        while (x < 0) {
            if (x > -1.0e-9) {
                if (x === 0) return NaN;
                return z / ((1.0 + 0.5772156649015329 * x) * x);
            }
            z /= x;
            x += 1.0;
        }
        while (x < 2.0) {
            if (x < 1.0e-9) {
                if (x === 0) return NaN;
                return z / ((1.0 + 0.5772156649015329 * x) * x);
            }
            z /= x;
            x += 1.0;
        }
        if (x === 2.0) return z;
        x -= 2.0;
        return (z * polevl(x, GAMMA_P, 6)) / polevl(x, GAMMA_Q, 7);
    }

    const LGAM_A = [8.11614167470508450300e-4, -5.95061904284301438324e-4, 7.93650340457716943945e-4,
        -2.77777777730099687205e-3, 8.33333333333331927722e-2];
    const LGAM_B = [-1.37825152569120859100e3, -3.88016315134637840924e4, -3.31612992738871184744e5,
        -1.16237097492762307383e6, -1.72173700820839662146e6, -8.53555664245765465627e5];
    const LGAM_C = [-3.51815701436523470549e2, -1.70642106651881159223e4, -2.20528590553854454839e5,
        -1.13933444367982507207e6, -2.53252307177582951285e6, -2.01889141433532773231e6];
    const LS2PI = 0.91893853320467274178;
    const MAXLGM = 2.556348e305;

    // lgam_sgn without the sign (lgam)
    function loggamma(x) {
        if (x === Infinity || x === -Infinity) return x;
        if (x < -34.0) {
            const q = -x;
            const w = loggamma(q);
            let p = Math.floor(q);
            if (p === q) return Infinity;
            let z = q - p;
            if (z > 0.5) {
                p += 1.0;
                z = p - q;
            }
            z = q * Math.sin(Math.PI * z);
            if (z === 0) return Infinity;
            return LOGPI - Math.log(z) - w;
        }
        if (x < 13.0) {
            let z = 1.0, p = 0.0, u = x;
            while (u >= 3.0) {
                p -= 1.0;
                u = x + p;
                z *= u;
            }
            while (u < 2.0) {
                if (u === 0) return Infinity;
                z /= u;
                p += 1.0;
                u = x + p;
            }
            if (z < 0) z = -z;
            if (u === 2.0) return Math.log(z);
            p -= 2.0;
            x += p;
            p = (x * polevl(x, LGAM_B, 5)) / p1evl(x, LGAM_C, 6);
            return Math.log(z) + p;
        }
        if (x > MAXLGM) return Infinity;
        let q = (x - 0.5) * Math.log(x) - x + LS2PI;
        if (x > 1.0e8) return q;
        const p = 1.0 / (x * x);
        if (x >= 1000.0) {
            q += ((7.9365079365079365079365e-4 * p - 2.7777777777777777777778e-3) * p
                + 0.0833333333333333333333) / x;
        } else {
            q += polevl(p, LGAM_A, 4) / x;
        }
        return q;
    }

    // sici.rs
    const SN = [-8.39167827910303881427e-11, 4.62591714427012837309e-8, -9.75759303843632795789e-6,
        9.76945438170435310816e-4, -4.13470316229406538752e-2, 1.00000000000000000302e0];
    const SD = [2.03269266195951942049e-12, 1.27997891179943299903e-9, 4.41827842801218905784e-7,
        9.96412122043875552487e-5, 1.42085239326149893930e-2, 9.99999999999999996984e-1];
    const CN = [2.02524002389102268789e-11, -1.35249504915790756375e-8, 3.59325051419993077021e-6,
        -4.74007206873407909465e-4, 2.89159652607555242092e-2, -1.00000000000000000080e0];
    const CD = [4.07746040061880559506e-12, 3.06780997581887812692e-9, 1.23210355685883423679e-6,
        3.17442024775032769882e-4, 5.10028056236446052392e-2, 4.00000000000000000080e0];
    const FN4 = [4.23612862892216586994e0, 5.45937717161812843388e0, 1.62083287701538329132e0,
        1.67006611831323023771e-1, 6.81020132472518137426e-3, 1.08936580650328664411e-4,
        5.48900223421373614008e-7];
    const FD4 = [8.16496634205391016773e0, 7.30828822505564552187e0, 1.86792257950184183883e0,
        1.78792052963149907262e-1, 7.01710668322789753610e-3, 1.10034357153915731354e-4,
        5.48900252756255700982e-7];
    const FN8 = [4.55880873470465315206e-1, 7.13715274100146711374e-1, 1.60300158222319456320e-1,
        1.16064229408124407915e-2, 3.49556442447859055605e-4, 4.86215430826454749482e-6,
        3.20092790091004902806e-8, 9.41779576128512936592e-11, 9.70507110881952024631e-14];
    const FD8 = [9.17463611873684053703e-1, 1.78685545332074536321e-1, 1.22253594771971293032e-2,
        3.58696481881851580297e-4, 4.92435064317881464393e-6, 3.21956939101046018377e-8,
        9.43720590350276732376e-11, 9.70507110881952025725e-14];
    const GN4 = [8.71001698973114191777e-2, 6.11379109952219284151e-1, 3.97180296392337498885e-1,
        7.48527737628469092119e-2, 5.38868681462177273157e-3, 1.61999794598934024525e-4,
        1.97963874140963632189e-6, 7.82579040744090311069e-9];
    const GD4 = [1.64402202413355338886e0, 6.66296701268987968381e-1, 9.88771761277688796203e-2,
        6.22396345441768420760e-3, 1.73221081474177119497e-4, 2.02659182086343991969e-6,
        7.82579218933534490868e-9];
    const GN8 = [6.97359953443276214934e-1, 3.30410979305632063225e-1, 3.84878767649974295920e-2,
        1.71718239052347903558e-3, 3.48941165502279436777e-5, 3.47131167084116673800e-7,
        1.70404452782044526189e-9, 3.85945925430276600453e-12, 3.14040098946363334640e-15];
    const GD8 = [1.68548898811011640017e0, 4.87852258695304967486e-1, 4.67913194259625806320e-2,
        1.90284426674399523638e-3, 3.68475504442561108162e-5, 3.57043223443740838771e-7,
        1.72693748966316146736e-9, 3.87830166023954706752e-12, 3.14040098946363335242e-15];

    // [Si(x), Ci(x)]
    function sici(x) {
        let sign = false, s, c;
        if (x < 0) {
            x = -x;
            sign = true;
        }
        if (x === 0) return [0.0, -Infinity];
        if (x > 1.0e9) {
            if (x === Infinity) return sign ? [-Math.PI / 2, NaN] : [Math.PI / 2, 0.0];
            s = Math.PI / 2 - Math.cos(x) / x;
            c = Math.sin(x) / x;
        } else if (x > 4.0) {
            const sx = Math.sin(x), cx = Math.cos(x), z = 1.0 / (x * x);
            let f, g;
            if (x < 8.0) {
                f = polevl(z, FN4, 6) / (x * p1evl(z, FD4, 7));
                g = (z * polevl(z, GN4, 7)) / p1evl(z, GD4, 7);
            } else {
                f = polevl(z, FN8, 8) / (x * p1evl(z, FD8, 8));
                g = (z * polevl(z, GN8, 8)) / p1evl(z, GD8, 9);
            }
            s = Math.PI / 2 - f * cx - g * sx;
            c = f * sx - g * cx;
        } else {
            const z = x * x;
            s = (x * polevl(z, SN, 5)) / polevl(z, SD, 5);
            c = (z * polevl(z, CN, 5)) / polevl(z, CD, 5);
            c = EULER + Math.log(x) + c;
        }
        return [sign ? -s : s, c];
    }

    // shichi.rs
    const S1 = [1.83889230173399459482e-17, -9.55485532279655569575e-17, 2.04326105980879882648e-16,
        1.09896949074905343022e-15, -1.31313534344092599234e-14, 5.93976226264314278932e-14,
        -3.47197010497749154755e-14, -1.40059764613117131000e-12, 9.49044626224223543299e-12,
        -1.61596181145435454033e-11, -1.77899784436430310321e-10, 1.35455469767246947469e-9,
        -1.03257121792819495123e-9, -3.56699611114982536845e-8, 1.44818877384267342057e-7,
        7.82018215184051295296e-7, -5.39919118403805073710e-6, -3.12458202168959833422e-5,
        8.90136741950727517826e-5, 2.02558474743846862168e-3, 2.96064440855633256972e-2,
        1.11847751047257036625e0];
    const S2 = [-1.05311574154850938805e-17, 2.62446095596355225821e-17, 8.82090135625368160657e-17,
        -3.38459811878103047136e-16, -8.30608026366935789136e-16, 3.93397875437050071776e-15,
        1.01765565969729044505e-14, -4.21128170307640802703e-14, -1.60818204519802480035e-13,
        3.34714954175994481761e-13, 2.72600352129153073807e-12, 1.66894954752839083608e-12,
        -3.49278141024730899554e-11, -1.58580661666482709598e-10, -1.79289437183355633342e-10,
        1.76281629144264523277e-9, 1.69050228879421288846e-8, 1.25391771228487041649e-7,
        1.16229947068677338732e-6, 1.61038260117376323993e-5, 3.49810375601053973070e-4,
        1.28478065259647610779e-2, 1.03665722588798326712e0];
    const C1 = [-8.12435385225864036372e-18, 2.17586413290339214377e-17, 5.22624394924072204667e-17,
        -9.48812110591690559363e-16, 5.35546311647465209166e-15, -1.21009970113732918701e-14,
        -6.00865178553447437951e-14, 7.16339649156028587775e-13, -2.93496072607599856104e-12,
        -1.40359438136491256904e-12, 8.76302288609054966081e-11, -4.40092476213282340617e-10,
        -1.87992075640569295479e-10, 1.31458150989474594064e-8, -4.75513930924765465590e-8,
        -2.21775018801848880741e-7, 1.94635531373272490962e-6, 4.33505889257316408893e-6,
        -6.13387001076494349496e-5, -3.13085477492997465138e-4, 4.97164789823116062801e-4,
        2.64347496031374526641e-2, 1.11446150876699213025e0];
    const C2 = [8.06913408255155572081e-18, -2.08074168180148170312e-17, -5.98111329658272336816e-17,
        2.68533951085945765591e-16, 4.52313941698904694774e-16, -3.10734917335299464535e-15,
        -4.42823207332531972288e-15, 3.49639695410806959872e-14, 6.63406731718911586609e-14,
        -3.71902448093119218395e-13, -1.27135418132338309016e-12, 2.74851141935315395333e-12,
        2.33781843985453438400e-11, 2.71436006377612442764e-11, -2.56600180000355990529e-10,
        -1.61021375163803438552e-9, -4.72543064876271773512e-9, -3.00095178028681682282e-9,
        7.79387474390914922337e-8, 1.06942765566401507066e-6, 1.59503164802313196374e-5,
        3.49592575153777996871e-4, 1.28475387530065247392e-2, 1.03665693917934275131e0];

    // 3F0(a1, a2, a3; z), an asymptotic series: z must be large enough
    function hyp3f0(a1, a2, a3, z) {
        const m = Math.pow(z, -1.0 / 3.0);
        const maxiter = Math.min(Math.trunc(m), 50);
        let term = 1.0, sum = term;
        for (let n = 0; n < maxiter; n++) {
            term *= ((a1 + n) * (a2 + n) * (a3 + n) * z) / (n + 1);
            sum += term;
            if (Math.abs(term) < 1e-13 * Math.abs(sum) || term === 0) break;
        }
        return Math.abs(term) > 1e-13 * Math.abs(sum) ? NaN : sum;
    }

    // [Shi(x), Chi(x)]
    function shichi(x) {
        let sign = false, s, c;
        if (x < 0) {
            x = -x;
            sign = true;
        }
        if (x === 0) return [0.0, -Infinity];
        if (x >= 8.0) {
            if (x < 18.0) {
                const a = (576.0 / x - 52.0) / 10.0, k = Math.exp(x) / x;
                s = k * chbevl(a, S1, 22);
                c = k * chbevl(a, C1, 23);
            } else if (x <= 88.0) {
                const a = (6336.0 / x - 212.0) / 70.0, k = Math.exp(x) / x;
                s = k * chbevl(a, S2, 23);
                c = k * chbevl(a, C2, 24);
            } else if (x > 1000.0) {
                return [sign ? -Infinity : Infinity, Infinity];
            } else {
                const a = hyp3f0(0.5, 1.0, 1.0, 4.0 / (x * x));
                const b = hyp3f0(1.0, 1.0, 1.5, 4.0 / (x * x));
                const si = (Math.cosh(x) / x) * a + (Math.sinh(x) / (x * x)) * b;
                const ci = (Math.sinh(x) / x) * a + (Math.cosh(x) / (x * x)) * b;
                return [sign ? -si : si, ci];
            }
        } else {
            const z = x * x;
            let a = 1.0, k = 2.0;
            s = 1.0;
            c = 0.0;
            for (;;) {
                a *= z / k;
                c += a / k;
                k += 1.0;
                a /= k;
                s += a / k;
                k += 1.0;
                if (!(Math.abs(a / s) > MACHEP)) break;
            }
            s *= x;
        }
        return [sign ? -s : s, EULER + Math.log(x) + c];
    }

    /****************************** real functions ******************************/

    const recip = (f) => (x) => 1 / f(x);

    // symjit function names -> implementations (code.rs's `VirtualTable`): `ln` is the natural
    // logarithm, `log` (as in SymPy) and `log10` the decimal one
    const REAL = {
        sin: Math.sin, cos: Math.cos, tan: Math.tan,
        csc: recip(Math.sin), sec: recip(Math.cos), cot: recip(Math.tan),
        sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh,
        csch: recip(Math.sinh), sech: recip(Math.cosh), coth: recip(Math.tanh),
        arcsin: Math.asin, arccos: Math.acos, arctan: Math.atan,
        arcsinh: Math.asinh, arccosh: Math.acosh, arctanh: Math.atanh,
        sinc: (x) => (x === 0 ? 1 : Math.sin(x) / x),
        exp: Math.exp, expm1: Math.expm1, exp2: (x) => 2 ** x,
        ln: Math.log, log: Math.log10, log10: Math.log10, log1p: Math.log1p, log2: Math.log2,
        erf, erfc, gamma, loggamma,
        Si: (x) => sici(x)[0], Ci: (x) => sici(x)[1],
        Shi: (x) => shichi(x)[0], Chi: (x) => shichi(x)[1],
        // C99 pow: pow(1, y) = 1 and pow(-1, +-inf) = 1 (JavaScript's Math.pow gives NaN)
        power: (x, y) => (x === 1 || (x === -1 && Math.abs(y) === Infinity) ? 1 : Math.pow(x, y)),
        cbrt: Math.cbrt, atan2: Math.atan2,
        // the phase of a real number: 0 or pi (atan2(0, x); pi for -0, NaN for NaN)
        arg: (x) => Math.atan2(0, x),
        random: (x) => Math.random() * x,
    };

    /****************************** complex functions ******************************/

    // complex numbers are [re, im]; num_complex's arithmetic (constants such as i, 1 and 2 are
    // complex numbers, multiplied and divided as num_complex does it: the signs of zeros and the
    // NaNs of infinite arguments depend on it)
    const add = ([a, b], [x, y]) => [a + x, b + y];
    const sub = ([a, b], [x, y]) => [a - x, b - y];
    const neg = ([a, b]) => [-a, -b];
    const mul = ([a, b], [x, y]) => [a * x - b * y, a * y + b * x];
    const div = ([a, b], [x, y]) => {
        const n = x * x + y * y;
        return [(a * x + b * y) / n, (b * x - a * y) / n];
    };
    const eq = ([a, b], [x, y]) => a === x && b === y;
    const ONE = [1, 0], TWO = [2, 0], I = [0, 1];
    const norm = ([a, b]) => Math.hypot(a, b);
    const carg = ([a, b]) => Math.atan2(b, a);
    const fromPolar = (r, t) => [r * Math.cos(t), r * Math.sin(t)];

    const c = {};
    c.exp = (z) => {
        const [re, im] = z;
        if (re === Infinity || re === -Infinity) {
            if (re < 0) {
                if (!Number.isFinite(im)) return [0, 0];
            } else if (im === 0 || !Number.isFinite(im)) {
                return [re, im === Infinity || im === -Infinity ? NaN : im];
            }
        } else if (Number.isNaN(re) && im === 0) {
            return z;
        }
        return fromPolar(Math.exp(re), im);
    };
    c.ln = (z) => [Math.log(norm(z)), carg(z)];
    // code.rs: e^z - 1 = (expm1(x) cos y - 2 sin^2(y/2), e^x sin y) for z = x + iy, which keeps
    // the low bits for small |z|; a real z gives (expm1(x), y), a non-finite one e^z - 1
    c.expm1 = (z) => {
        const [x, y] = z;
        if (y === 0) return [Math.expm1(x), y];
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
            const e = c.exp(z);
            return [e[0] - 1, e[1]];
        }
        const h = Math.sin(0.5 * y);
        return [Math.expm1(x) * Math.cos(y) - 2 * h * h, Math.exp(x) * Math.sin(y)];
    };
    // code.rs: ln(1 + z) = (log1p(x (2 + x) + y^2) / 2, atan2(y, 1 + x)) for |x|, |y| < 0.5; a real
    // z >= -1 gives (log1p(x), y), anything else ln(1 + z)
    c.log1p = (z) => {
        const [x, y] = z;
        if (y === 0 && x >= -1) return [Math.log1p(x), y];
        if (Math.abs(x) < 0.5 && Math.abs(y) < 0.5) {
            return [0.5 * Math.log1p(x * (2 + x) + y * y), Math.atan2(y, 1 + x)];
        }
        return c.ln(add(ONE, z));
    };
    c.sqrt = (z) => {
        const [re, im] = z;
        if (im === 0) {
            if (!signbit(re)) return [Math.sqrt(re), im];
            const r = Math.sqrt(-re);
            return [0, signbit(im) ? -r : r];
        }
        if (re === 0) {
            const x = Math.sqrt(Math.abs(im) / 2);
            return [x, signbit(im) ? -x : x];
        }
        return fromPolar(Math.sqrt(norm(z)), carg(z) / 2);
    };
    c.cbrt = (z) => {
        const [re, im] = z;
        if (im === 0) {
            if (!signbit(re)) return [Math.cbrt(re), im];
            const r = Math.cbrt(-re) / 2;
            const i = Math.sqrt(3) * r;
            return [r, signbit(im) ? -i : i];
        }
        if (re === 0) {
            const i = Math.cbrt(Math.abs(im)) / 2;
            const r = Math.sqrt(3) * i;
            return [r, signbit(im) ? -i : i];
        }
        return fromPolar(Math.cbrt(norm(z)), carg(z) / 3);
    };
    // z^w = exp(w ln z), and 1 for w = 0: 0^0 = 1, 0^w = 0 for Re w > 0, inf for Re w < 0
    c.pow = (z, w) => (w[0] === 0 && w[1] === 0 ? ONE : c.exp(mul(w, c.ln(z))));
    c.sin = ([a, b]) => [Math.sin(a) * Math.cosh(b), Math.cos(a) * Math.sinh(b)];
    c.cos = ([a, b]) => [Math.cos(a) * Math.cosh(b), -Math.sin(a) * Math.sinh(b)];
    c.sinh = ([a, b]) => [Math.sinh(a) * Math.cos(b), Math.cosh(a) * Math.sin(b)];
    c.cosh = ([a, b]) => [Math.cosh(a) * Math.cos(b), Math.sinh(a) * Math.sin(b)];
    // arcsin z = -i ln(sqrt(1 - z^2) + iz), arccos z = -i ln(i sqrt(1 - z^2) + z)
    c.asin = (z) => mul(neg(I), c.ln(add(c.sqrt(sub(ONE, mul(z, z))), mul(I, z))));
    c.acos = (z) => mul(neg(I), c.ln(add(mul(I, c.sqrt(sub(ONE, mul(z, z)))), z)));
    // arctan z = (ln(1 + iz) - ln(1 - iz)) / 2i
    c.atan = (z) => {
        if (eq(z, I)) return [0, Infinity];
        if (eq(z, neg(I))) return [0, -Infinity];
        return div(sub(c.ln(add(ONE, mul(I, z))), c.ln(sub(ONE, mul(I, z)))), mul(TWO, I));
    };
    c.asinh = (z) => c.ln(add(z, c.sqrt(add(ONE, mul(z, z)))));
    // arccosh z = 2 ln(sqrt((z + 1)/2) + sqrt((z - 1)/2))
    c.acosh = (z) => mul(TWO, c.ln(add(c.sqrt(div(add(z, ONE), TWO)), c.sqrt(div(sub(z, ONE), TWO)))));
    c.atanh = (z) => {
        if (eq(z, ONE)) return [Infinity, 0];
        if (eq(z, neg(ONE))) return [-Infinity, 0];
        return div(sub(c.ln(add(ONE, z)), c.ln(sub(ONE, z))), TWO);
    };
    // code.rs: 1/w by Smith's algorithm (no overflow for large |w|); 1/inf is 0 with the signs
    // of w's parts
    c.recip = ([re, im]) => {
        if (Math.abs(re) === Infinity || Math.abs(im) === Infinity) return [copysign(0, re), copysign(0, im)];
        if (Math.abs(re) >= Math.abs(im)) {
            const r = im / re, d = re + im * r;
            return [1 / d, -r / d];
        }
        const r = re / im, d = re * r + im;
        return [r / d, -1 / d];
    };
    // code.rs: tanh z = (sinh x cosh x + i sin y cos y) / (sinh^2 x + cos^2 y), which neither
    // overflows (for |x| > 22, tanh z = +-1 + 4i sin y cos y e^(-2|x|)) nor cancels near the poles
    c.tanh = ([x, y]) => {
        const sy = Math.sin(y), cy = Math.cos(y);
        if (Math.abs(x) > 22) return [copysign(1, x), 4 * sy * cy * Math.exp(-2 * Math.abs(x))];
        const s = Math.sinh(x), ch = Math.cosh(x), d = s * s + cy * cy;
        return [(s * ch) / d, (sy * cy) / d];
    };
    // tan z = -i tanh(iz)
    c.tan = ([x, y]) => {
        const [a, b] = c.tanh([-y, x]);
        return [b, -a];
    };

    const unary = (f) => (re, im) => f([re, im]);
    const COMPLEX = {
        cplx_sin: unary(c.sin), cplx_cos: unary(c.cos), cplx_tan: unary(c.tan),
        cplx_csc: unary((z) => c.recip(c.sin(z))), cplx_sec: unary((z) => c.recip(c.cos(z))),
        cplx_cot: unary((z) => c.recip(c.tan(z))),
        cplx_sinh: unary(c.sinh), cplx_cosh: unary(c.cosh), cplx_tanh: unary(c.tanh),
        cplx_csch: unary((z) => c.recip(c.sinh(z))), cplx_sech: unary((z) => c.recip(c.cosh(z))),
        cplx_coth: unary((z) => c.recip(c.tanh(z))),
        cplx_sinc: unary((z) => (z[0] === 0 && z[1] === 0 ? ONE : div(c.sin(z), z))),
        cplx_arcsin: unary(c.asin), cplx_arccos: unary(c.acos), cplx_arctan: unary(c.atan),
        cplx_arcsinh: unary(c.asinh), cplx_arccosh: unary(c.acosh), cplx_arctanh: unary(c.atanh),
        cplx_root: unary(c.sqrt), cplx_cbrt: unary(c.cbrt),
        cplx_exp: unary(c.exp), cplx_ln: unary(c.ln), cplx_log: unary(c.ln),
        cplx_expm1: unary(c.expm1), cplx_log1p: unary(c.log1p),
        // num_complex: ln(z) / ln 10, each part divided by the real constant
        cplx_log10: unary((z) => c.ln(z).map((v) => v / Math.LN10)),
        cplx_arg: unary((z) => [carg(z), 0]),
        cplx_power: (a, b, x, y) => c.pow([a, b], [x, y]),
        cplx_random: (a, b) => mul([Math.random(), Math.random()], [a, b]),
    };

    /** The math functions a module may import, by symjit name. */
    const MATH = Object.freeze({ ...REAL, ...COMPLEX });

    // ---- registry of instances ----
    const models = [null]; // handle 0 means failure
    const free = [];
    let error = "";

    const describe = (e) => String((e && e.stack) || e);

    // the view of a model's memory; `memory.grow` detaches the old buffer, which leaves the
    // old views with length 0 (cheaper to test than comparing `memory.buffer`)
    const viewOf = (m) => {
        let v = m.view;
        if (v.length === 0) v = m.view = new Float64Array(m.memory.buffer);
        return v;
    };

    const shapeOf = (module) => {
        const sections = WebAssembly.Module.customSections(module, "symjit");
        if (sections.length !== 1) throw new Error("not a symjit-wasm module (no `symjit` section)");
        return JSON.parse(new TextDecoder().decode(sections[0]));
    };

    // A module that calls registered implementations (Rust closures) imports the memory and
    // the function table of the Symbolica instance (symjit-wasm's "shared" module).
    const isShared = (module) =>
        WebAssembly.Module.imports(module).some((i) => i.kind === "memory");

    // Instantiate the module of `bytesLen` bytes at `bytesPtr`; `inputs` and `outputs` are the
    // expected numbers of f64 inputs and outputs. A shared module gets the `blockLen` bytes at
    // `blockPtr` of the Symbolica memory for its stack and its model memory. Returns a handle
    // > 0, or 0 on failure.
    const instantiate = (bytesPtr, bytesLen, inputs, outputs, blockPtr, blockLen) => {
        try {
            bytesPtr >>>= 0;
            blockPtr >>>= 0;
            const bytes = env.u8().slice(bytesPtr, bytesPtr + bytesLen);
            // Synchronous compilation: browsers refuse large modules on the main thread
            // (RangeError); run Symbolica in a worker there.
            const module = new WebAssembly.Module(bytes);
            const shape = shapeOf(module);
            if (shape.states !== 0 || shape.params !== inputs || shape.obs !== outputs) {
                throw new Error(
                    `module shape ${JSON.stringify(shape)} does not match ${inputs} inputs and ` +
                    `${outputs} outputs`);
            }
            const missing = WebAssembly.Module.imports(module)
                .filter((i) => i.kind === "function" && !(i.name in MATH))
                .map((i) => i.name);
            if (missing.length > 0) throw new Error(`no implementation for: ${missing.join(", ")}`);
            const m = {
                module, nin: shape.params, nout: shape.obs, shared: isShared(module),
                busy: false, broken: null,
            };
            if (m.shared) {
                const imports = { ...MATH, memory: env.memory, __indirect_function_table: env.table };
                const exports = new WebAssembly.Instance(module, { symjit: imports }).exports;
                const lo = (blockPtr + 15) & ~15;
                const stack = (exports.__stack_size.value + 15) & ~15;
                m.memOff = lo + stack;
                if (m.memOff + 8 * Math.max(1, shape.mem) > blockPtr + blockLen) {
                    throw new Error(`the block of ${blockLen} bytes is too small for the stack of the module`);
                }
                exports.__stack_limit.value = lo;
                exports.__stack_pointer.value = m.memOff;
                m.run = exports.run;
                m.sp = exports.__stack_pointer;
            } else {
                m.imports = { symjit: MATH };
                start(m, shape);
            }
            const handle = free.length > 0 ? free.pop() : models.length;
            models[handle] = m;
            return handle;
        } catch (e) {
            error = `Could not instantiate the WebAssembly JIT module: ${describe(e)}`;
            return 0;
        }
    };

    // Instantiate the module of the unshared model `m` (again), with the inputs and then the
    // model memory (the outputs first) above `__heap_base` of its own memory. `shape` is given
    // the first time.
    const start = (m, shape) => {
        const { run, memory, __heap_base } =
            new WebAssembly.Instance(m.module, m.imports).exports;
        if (shape !== undefined) {
            m.parOff = (__heap_base.value + 7) & ~7;
            m.memOff = m.parOff + 8 * Math.max(1, shape.params);
            m.top = m.memOff + 8 * Math.max(1, shape.mem);
            m.pidx = m.parOff >>> 3;
            m.oidx = m.memOff >>> 3;
        }
        const pages = Math.ceil(m.top / 65536) - memory.buffer.byteLength / 65536;
        if (pages > 0) memory.grow(pages);
        m.run = run;
        m.memory = memory;
        m.view = new Float64Array(memory.buffer);
    };

    // Instantiate the unshared model `m` again after an exception unwound through it. symjit-wasm
    // lowers the (private) stack pointer of such a module on entry and restores it only when it
    // returns, so every such exception would leak a stack frame, until the module only reports
    // an exhausted stack (symjit-wasm issue 6). Return whether the module is usable; if not,
    // `m.broken` describes the failure.
    const restart = (m) => {
        try {
            start(m);
            return true;
        } catch (e) {
            m.broken = `the WebAssembly JIT module could not be instantiated again: ${describe(e)}`;
            return false;
        }
    };

    const EXHAUSTED = "the stack of the WebAssembly JIT module is exhausted";

    // The rows of a shared model `m`, which runs in the Symbolica memory: it reads each row of
    // inputs in place and writes the outputs to its model memory, from which they are copied.
    // The stack pointer is restored after every call, also when a call throws.
    const evaluateShared = (m, inPtr, outPtr, rows) => {
        const nin = m.nin, nout = m.nout, run = m.run, sp = m.sp, memOff = m.memOff;
        const top = sp.value, o = memOff >>> 3;
        const aligned = (outPtr & 7) === 0;
        let ip = inPtr, op = outPtr;
        for (let r = 0; r < rows; r++) {
            let status;
            try {
                status = run(memOff, 0, 0, ip);
            } finally {
                sp.value = top;
            }
            if (status !== 0) {
                error = EXHAUSTED;
                return status;
            }
            if (aligned) {
                const h = env.f64();
                h.copyWithin(op >>> 3, o, o + nout);
            } else {
                const h = env.f64(), d = new DataView(env.u8().buffer);
                for (let k = 0; k < nout; k++) d.setFloat64(op + 8 * k, h[o + k], true);
            }
            ip += 8 * nin;
            op += 8 * nout;
        }
        return 0;
    };

    // The rows of an unshared model `m`, which has its own memory: each row of inputs is
    // copied in and its outputs out. Offsets that are not both multiples of 8 (for example
    // the data of an unaligned NumPy array) are accessed through a DataView instead of the
    // Float64Array, whose index would drop the low bits of the offset.
    const evaluateOwn = (m, inPtr, outPtr, rows) => {
        const nin = m.nin, nout = m.nout, p = m.pidx, o = m.oidx;
        const run = m.run, memOff = m.memOff, parOff = m.parOff;
        const aligned = ((inPtr | outPtr) & 7) === 0;
        let ip = inPtr, op = outPtr;
        for (let r = 0; r < rows; r++) {
            let v = viewOf(m);
            if (aligned) {
                const h = env.f64();
                for (let k = 0; k < nin; k++) v[p + k] = h[(ip >>> 3) + k];
            } else {
                const d = new DataView(env.u8().buffer);
                for (let k = 0; k < nin; k++) v[p + k] = d.getFloat64(ip + 8 * k, true);
            }
            const status = run(memOff, 0, 0, parOff);
            if (status !== 0) {
                error = EXHAUSTED;
                return status;
            }
            v = viewOf(m);
            if (aligned) {
                const h = env.f64();
                for (let k = 0; k < nout; k++) h[(op >>> 3) + k] = v[o + k];
            } else {
                const d = new DataView(env.u8().buffer);
                for (let k = 0; k < nout; k++) d.setFloat64(op + 8 * k, v[o + k], true);
            }
            ip += 8 * nin;
            op += 8 * nout;
        }
        return 0;
    };

    // Evaluate the module `handle` on `rows` rows of inputs at byte offset `inPtr` (row-major
    // f64), writing the outputs at `outPtr`. Returns 0 on success, or a nonzero status
    // described by lastError(). Registered implementations may grow the Symbolica memory, so
    // its views are refreshed after every run.
    //
    // The model memory is not zeroed between rows: a module of a Symbolica evaluator has no
    // states, its model memory only holds the outputs, which every run writes before reading
    // them, and its temporaries live in locals and on its stack.
    //
    // An exception in the evaluation of an unshared module (for example in a math function)
    // gives status -1, after the module is instantiated again so that the evaluator stays
    // usable (see `restart`). An exception in a shared module is passed on to the caller
    // instead: it may have unwound through Rust frames of a registered implementation (for
    // example the trap of a panic with panic=abort), so the Rust state cannot be trusted.
    const evaluate = (handle, inPtr, outPtr, rows) => {
        const m = models[handle];
        if (!m) {
            error = `invalid WebAssembly JIT handle ${handle}`;
            return -2;
        }
        if (m.broken !== null) {
            error = m.broken;
            return -1;
        }
        if (m.busy) {
            error = "a callback evaluated the JIT-compiled evaluator that is calling it";
            return -3;
        }
        m.busy = true;
        try {
            inPtr >>>= 0;
            outPtr >>>= 0;
            if (m.shared) return evaluateShared(m, inPtr, outPtr, rows);
            return evaluateOwn(m, inPtr, outPtr, rows);
        } catch (e) {
            error = `WebAssembly JIT evaluation failed: ${describe(e)}`;
            if (m.shared) throw e;
            if (!restart(m)) error += `; ${m.broken}`;
            return -1;
        } finally {
            m.busy = false;
        }
    };

    // Forget the module `handle`.
    const release = (handle) => {
        if (handle > 0 && models[handle]) {
            models[handle] = null;
            free.push(handle);
        }
    };

    return { instantiate, evaluate, release, lastError: () => error, MATH };
}

// ==== ES module interface (wasm-bindgen) ====
// Everything below is for the wasm-bindgen host only (src/evaluate/jit/wasm/host/bindgen.rs).
//
// The module keeps no state: several Symbolica instances in one JavaScript realm (for example
// a package that is imported twice) share this module, but each has its own memory and table.
// Each instance therefore creates its own host with `symbolicaJITInit`, keeps it (as a JsValue
// owned by the instance) and passes it to every other function.

// Create the host of a Symbolica instance with its memory and function table. Returns the host,
// or null on failure.
export function symbolicaJITInit(memory, table) {
    try {
        let f64 = new Float64Array(memory.buffer);
        let u8 = new Uint8Array(memory.buffer);
        return createSymbolicaJIT({
            f64: () => (f64.length === 0 ? (f64 = new Float64Array(memory.buffer)) : f64),
            u8: () => (u8.length === 0 ? (u8 = new Uint8Array(memory.buffer)) : u8),
            memory,
            table,
        });
    } catch (e) {
        return null;
    }
}

export function symbolicaJITInstantiate(jit, bytesPtr, bytesLen, inputs, outputs, blockPtr, blockLen) {
    return jit.instantiate(bytesPtr, bytesLen, inputs, outputs, blockPtr, blockLen);
}

export function symbolicaJITEvaluate(jit, handle, inPtr, outPtr, rows) {
    return jit.evaluate(handle, inPtr, outPtr, rows);
}

export function symbolicaJITRelease(jit, handle) {
    jit.release(handle);
}

export function symbolicaJITLastError(jit) {
    return jit.lastError();
}
