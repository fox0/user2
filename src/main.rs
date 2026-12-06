use std::fs;
use std::path::Path;

use fastembed::{TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel};

fn get_embedding_model() -> anyhow::Result<TextEmbedding> {
    let model_dir = Path::new("/home/fox/download/USER2-base/onnx/");

    let onnx_file = fs::read(model_dir.join("model.onnx"))?;

    let tokenizer_files = TokenizerFiles {
        tokenizer_file: fs::read(model_dir.join("tokenizer.json"))?,
        config_file: fs::read(model_dir.join("config.json"))?,
        special_tokens_map_file: fs::read(model_dir.join("special_tokens_map.json"))?,
        tokenizer_config_file: fs::read(model_dir.join("tokenizer_config.json"))?,
    };

    let model = UserDefinedEmbeddingModel::new(onnx_file, tokenizer_files);

    Ok(TextEmbedding::try_new_from_user_defined(
        model,
        Default::default(),
    )?)
}

fn main() -> anyhow::Result<()> {
    let mut model = get_embedding_model()?;

    let documents = vec!["Hello, world!", "Привет, мир"];
    let embeddings = model.embed(documents, None)?;
    println!("{}", embeddings.len());
    println!("Размерность: {}", embeddings[0].len()); // 768
    // println!("{:#?}", embeddings);

    let mut buffer = String::new();
    loop {
        std::io::stdin().read_line(&mut buffer)?;
        let embeddings = model.embed(vec![buffer.clone()], None)?;
        println!("{}", embeddings.len());
        println!("Размерность: {}", embeddings[0].len()); // 768
    }

    // Ok(())
}

// let env = ort::init_from("/usr/lib/x86_64-linux-gnu/libonnxruntime.so").unwrap().build().unwrap();

// let session = Session::builder(&env)
//     .unwrap()
//     .with_optimization_level(GraphOptimizationLevel::Level2)
//     .unwrap()
//     .with_intra_threads(4)
//     .unwrap()
//     .commit_from_file("/home/fox/download/USER2-base/onnx/model.onnx")
//     .unwrap();
