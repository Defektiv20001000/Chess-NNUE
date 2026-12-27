using ChessEngine;

Console.OutputEncoding = System.Text.Encoding.UTF8;
Console.SetOut(new StreamWriter(Console.OpenStandardOutput(), Console.OutputEncoding) { AutoFlush = true });

string WeightsFile = Path.Combine(AppContext.BaseDirectory, "nnue_weights.bin");
var net = new NeuralNet();

if (File.Exists(WeightsFile))
{
    net.Load(WeightsFile);
}

if (args.Length > 0 && args[0] == "train")
{
    var trainer = new SelfPlayTrainer(net, WeightsFile);
    trainer.RunTraining(totalGames: 25000, searchDepth: 4, learningRate: 0.00004f);
    return;
}

var uci = new UciHandler(net, WeightsFile);
uci.Loop();