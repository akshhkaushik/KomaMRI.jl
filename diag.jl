using Statistics
# Scratch diagnostics for the lit-12 tutorial (verify branch only, not for the PR)
using KomaMRI, Suppressor

const Nx = 32; const Ny = 32
const FOV = 64e-3; const Δt = 20e-6
const Tadc = (Nx - 1) * Δt
const Gx = 1 / (γ * Δt * FOV)
const B1 = 5e-6
const dur90 = 1 / (4 * γ * B1)
const dur180 = 2 * dur90

phase_encode(lin) = Grad((lin - (Ny - 1) / 2) * Gx * Δt / Tadc, Tadc)

function spin_echo(; TR, TE, Ny=Ny)
    seq = Sequence()
    rf90 = RF(B1, dur90); rf180 = RF(B1, dur180)
    adc = ADC(Nx, Tadc); readout = Grad(Gx, Tadc); prewinder = Grad(-Gx / 2, Tadc)
    t90c = dur90 / 2; t180c = t90c + TE / 2; tro = t90c + TE - Tadc / 2
    d1 = t180c - dur180 / 2 - dur90
    d2 = tro - Tadc - (t180c + dur180 / 2)
    d3 = TR - (tro + Tadc)
    @addblock for lin in 0:(Ny - 1)
        seq += rf90; seq += Delay(d1); seq += rf180; seq += Delay(d2)
        seq += (x=prewinder, y=phase_encode(lin))
        seq += (x=readout, adc, LabelSet(lin, "LIN"))
        seq += Delay(d3)
    end
    return seq
end

sys = Scanner()
println("--- 1-spin check (single line, TR=0.5, TE=0.01)")
for (name, ρ, T1, T2) in [("CSF",1.0,4.0,2.0),("Fat",1.0,0.25,0.06),("GM",0.85,1.2,0.08),("WM",0.70,0.8,0.06)]
    o = Phantom(x=[0.0], y=[0.0], ρ=[ρ], T1=[T1], T2=[T2])
    raw = @suppress simulate(o, spin_echo(TR=0.5, TE=0.01, Ny=1), sys)
    sig = abs(raw.profiles[1].data[div(Nx,2)+1])
    ana = ρ * (1 - exp(-0.5 / T1)) * exp(-0.01 / T2)
    println(rpad(name,4), " sim=", round(sig; digits=5), " ana=", round(ana; digits=5), " ratio=", round(sig/ana; digits=3))
end

println("--- 4-compartment phantom")
const NN = 16; const Δs = 1e-3; const c = 16e-3
function comp(cx, cy, ρ, T1, T2)
    s = ((1:NN) .- (NN + 1) / 2) .* Δs
    (; x=vec(cx .+ s * ones(NN)'), y=vec(cy .+ ones(NN) * s'), ρ=fill(ρ, NN^2), T1=fill(T1, NN^2), T2=fill(T2, NN^2))
end
tis = ["CSF" => comp(-c, c, 1.0, 4.0, 2.0), "Fat" => comp(c, c, 1.0, 0.25, 0.06),
       "GM" => comp(-c, -c, 0.85, 1.2, 0.08), "WM" => comp(c, -c, 0.70, 0.8, 0.06)]
obj = Phantom(; name="Four", x=reduce(vcat, [t[2].x for t in tis]), y=reduce(vcat, [t[2].y for t in tis]),
    ρ=reduce(vcat, [t[2].ρ for t in tis]), T1=reduce(vcat, [t[2].T1 for t in tis]), T2=reduce(vcat, [t[2].T2 for t in tis]))

function recon(TR, TE)
    raw = @suppress simulate(obj, spin_echo(TR=TR, TE=TE), sys)
    dc = sum(abs.(raw.profiles[p].data[div(Nx,2)+1]) for p in 1:Ny) / Ny
    raw.params["trajectory"] = "cartesian"
    raw.params["encodedSize"] = [Nx, Ny, 1]
    raw.params["reconSize"] = [Nx, Ny, 1]
    img = abs.(reconstruction(AcquisitionData(raw; estimateProfileCenter=true), Dict{Symbol,Any}()))[:, :, 1]
    return img, dc
end

for (n, TR, TE) in [("PD",4.0,0.01),("T1w",0.5,0.01),("T2w",4.0,0.1)]
    img, dc = recon(TR, TE)
    h = div(Nx, 2)
    q = [mean(img[1:h, 1:h]), mean(img[1:h, h+1:end]), mean(img[h+1:end, 1:h]), mean(img[h+1:end, h+1:end])]
    qc = [mean(img[div(h,2):div(h,2)+5, div(h,2):div(h,2)+5]), mean(img[div(h,2):div(h,2)+5, h+div(h,2):h+div(h,2)+5]),
          mean(img[h+div(h,2):h+div(h,2)+5, div(h,2):div(h,2)+5]), mean(img[h+div(h,2):h+div(h,2)+5, h+div(h,2):h+div(h,2)+5])]
    println(n, " dc=", round(dc; digits=4))
    println("   quadrant ", round.(q ./ maximum(q); digits=3))
    println("   centre   ", round.(qc ./ maximum(qc); digits=3))
end
