fn main() {
    #[cfg(target_os = "windows")]
    {
        println!("cargo:rerun-if-changed=assets/velox.rc");
        println!("cargo:rerun-if-changed=assets/velox.ico");
        let _ = embed_resource::compile("assets/velox.rc", embed_resource::NONE);
    }
}
